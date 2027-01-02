from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal

from tear_pbt.gen.collections import draw_collection_elements, resolve_bounds
from tear_pbt.gen.core import Gen
from tear_pbt.gen.primitives import draw_int_range
from tear_pbt.source import ChoiceSource

CharsetName = Literal["alphanumeric", "ascii_printable", "ascii", "unicode"]

TOTAL_UNICODE_SCALARS = 0x110000 - 0x800
_SURROGATE_START = 0xD800
_SURROGATE_END = 0xDFFF

_PRIORITY_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0061, 0x007A, "ascii_lower"),
    (0x0041, 0x005A, "ascii_upper"),
    (0x0030, 0x0039, "ascii_digit"),
    (0x0020, 0x0020, "space"),
    (0x0021, 0x002F, "ascii_punct_1"),
    (0x003A, 0x0040, "ascii_punct_2"),
    (0x005B, 0x0060, "ascii_punct_3"),
    (0x007B, 0x007E, "ascii_punct_4"),
    (0x000A, 0x000A, "lf"),
    (0x000D, 0x000D, "cr"),
    (0x0009, 0x0009, "tab"),
    (0x0000, 0x0000, "nul"),
    (0x0001, 0x0008, "ascii_ctrl_1"),
    (0x000B, 0x000C, "ascii_ctrl_2"),
    (0x000E, 0x001F, "ascii_ctrl_3"),
    (0x007F, 0x007F, "del"),
    (0x00A0, 0x00FF, "latin1_supplement"),
    (0x0080, 0x009F, "c1_controls"),
    (0x0300, 0x036F, "combining_diacriticals"),
    (0x200B, 0x200F, "zero_width_and_bidi_marks"),
    (0x202A, 0x202E, "bidi_embeddings_overrides"),
    (0xFEFF, 0xFEFF, "bom"),
    (0xD7FB, 0xD7FF, "bmp_pre_surrogate_edge"),
    (0xE000, 0xE004, "private_use_start_edge"),
    (0xFFFD, 0xFFFF, "specials_and_nonchars"),
    (0x10000, 0x10004, "astral_start_edge"),
    (0x1F600, 0x1F64F, "emoticons"),
    (0x10FFFB, 0x10FFFF, "max_scalar_edge"),
)

EDGE_CODEPOINTS: tuple[int, ...] = (
    0x0000,
    0x000A,
    0x0020,
    0x0022,
    0x0025,
    0x0027,
    0x005C,
    0x007F,
    0x00E9,
    0x0301,
    0x200B,
    0x202E,
    0xD7FF,
    0xE000,
    0xFEFF,
    0xFFFD,
    0xFFFF,
    0x10000,
    0x1F642,
    0x10FFFF,
)

BYTE_EDGES: tuple[int, ...] = (0, 255, 1, 127, 128)


@dataclass(frozen=True, slots=True)
class CharSegment:
    label: str
    start: int
    end: int
    rank_offset: int
    count: int


@dataclass(frozen=True, slots=True)
class CharsetDef:
    total: int
    segments: tuple[CharSegment, ...]
    offsets: tuple[int, ...]
    edge_ranks: tuple[int, ...]


def _build_unicode_segments() -> tuple[CharSegment, ...]:
    free: list[tuple[int, int]] = [(0x0000, 0xD7FF), (0xE000, 0x10FFFF)]
    for lo, hi, _ in _PRIORITY_RANGES:
        next_free: list[tuple[int, int]] = []
        for a, b in free:
            if hi < a or lo > b:
                next_free.append((a, b))
            else:
                if a < lo:
                    next_free.append((a, lo - 1))
                if hi < b:
                    next_free.append((hi + 1, b))
        free = next_free

    ordered: list[tuple[int, int, str]] = list(_PRIORITY_RANGES)
    for i, (a, b) in enumerate(free):
        ordered.append((a, b, f"unicode_rest_{i}"))

    segments: list[CharSegment] = []
    rank_offset = 0
    for start, end, label in ordered:
        count = end - start + 1
        segments.append(CharSegment(label=label, start=start, end=end, rank_offset=rank_offset, count=count))
        rank_offset += count
    return tuple(segments)


def _cp_to_rank_in_segments(segments: tuple[CharSegment, ...], cp: int) -> int | None:
    for s in segments:
        if s.start <= cp <= s.end:
            return s.rank_offset + (cp - s.start)
    return None


def _make_charset_def(segments: tuple[CharSegment, ...]) -> CharsetDef:
    offsets = tuple(s.rank_offset for s in segments)
    total = sum(s.count for s in segments)
    edge_ranks: list[int] = []
    for cp in EDGE_CODEPOINTS:
        r = _cp_to_rank_in_segments(segments, cp)
        if r is not None:
            edge_ranks.append(r)
    return CharsetDef(total=total, segments=segments, offsets=offsets, edge_ranks=tuple(edge_ranks))


def _subset_segments(all_segments: tuple[CharSegment, ...], count: int) -> tuple[CharSegment, ...]:
    out: list[CharSegment] = []
    rank_offset = 0
    for i in range(count):
        s = all_segments[i]
        out.append(
            CharSegment(
                label=s.label,
                start=s.start,
                end=s.end,
                rank_offset=rank_offset,
                count=s.count,
            )
        )
        rank_offset += s.count
    return tuple(out)


_UNICODE_SEGMENTS = _build_unicode_segments()

_CHARSETS: dict[str, CharsetDef] = {
    "alphanumeric": _make_charset_def(_subset_segments(_UNICODE_SEGMENTS, 3)),
    "ascii_printable": _make_charset_def(_subset_segments(_UNICODE_SEGMENTS, 8)),
    "ascii": _make_charset_def(_subset_segments(_UNICODE_SEGMENTS, 16)),
    "unicode": _make_charset_def(_UNICODE_SEGMENTS),
}


def get_charset_def(charset: CharsetName) -> CharsetDef:
    defn = _CHARSETS.get(charset)
    if defn is None:
        raise ValueError(f"Unknown charset: {charset!r}")
    return defn


def rank_to_codepoint(charset: CharsetName, rank: int) -> int:
    defn = get_charset_def(charset)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 or rank >= defn.total:
        raise ValueError(f"Rank {rank!r} out of range [0, {defn.total - 1}] for {charset}")
    idx = bisect_right(defn.offsets, rank) - 1
    seg = defn.segments[idx]
    return seg.start + (rank - seg.rank_offset)


def codepoint_to_rank(charset: CharsetName, cp: int) -> int:
    defn = get_charset_def(charset)
    r = _cp_to_rank_in_segments(defn.segments, cp)
    if r is None:
        raise ValueError(f"Code point U+{cp:04X} is not in charset {charset}")
    return r


def draw_char(src: ChoiceSource, charset: CharsetName = "unicode") -> str:
    defn = get_charset_def(charset)
    size = defn.total
    edges = defn.edge_ranks
    if src.is_exploring and src.bias_enabled and edges:
        assert src.rng is not None
        if src.rng.below(8) == 0:
            rk = edges[src.rng.below(len(edges))]
            src.record_explored_atom(rk, size, 0)
            return chr(rank_to_codepoint(charset, rk))
    rk = src.draw_atom(size, 0)
    return chr(rank_to_codepoint(charset, rk))


def char(charset: CharsetName = "unicode") -> Gen[str]:
    get_charset_def(charset)
    return Gen(lambda src: draw_char(src, charset))


def _scalar_count(start_cp: int, end_cp: int) -> int:
    span = end_cp - start_cp + 1
    gap_lo = max(start_cp, _SURROGATE_START)
    gap_hi = min(end_cp, _SURROGATE_END)
    surrogates = (gap_hi - gap_lo + 1) if gap_lo <= gap_hi else 0
    return span - surrogates


def _scalar_at(start_cp: int, offset: int) -> int:
    cp = start_cp + offset
    if start_cp < _SURROGATE_START and cp >= _SURROGATE_START:
        return cp + (_SURROGATE_END - _SURROGATE_START + 1)
    return cp


def char_range(start: str, end: str) -> Gen[str]:
    if not isinstance(start, str) or not isinstance(end, str) or len(start) != 1 or len(end) != 1:
        raise ValueError("char_range requires single-character strings")
    start_cp = ord(start)
    end_cp = ord(end)
    if _SURROGATE_START <= start_cp <= _SURROGATE_END or _SURROGATE_START <= end_cp <= _SURROGATE_END:
        raise ValueError("char_range endpoints must be Unicode scalar values")
    if start_cp > end_cp:
        raise ValueError(f"char_range start {start!r} > end {end!r}")
    count = _scalar_count(start_cp, end_cp)

    def _draw(src: ChoiceSource) -> str:
        if count == 1:
            src.draw_atom(1, 0)
            offset = 0
        elif src.is_exploring and src.bias_enabled:
            assert src.rng is not None
            if src.rng.below(8) == 0:
                offset = 0 if src.rng.below(2) == 0 else count - 1
                src.record_explored_atom(offset, count, 0)
            else:
                offset = src.draw_atom(count, 0)
        else:
            offset = src.draw_atom(count, 0)
        return chr(_scalar_at(start_cp, offset))

    return Gen(_draw)


def draw_string(
    src: ChoiceSource,
    min_len: int = 0,
    max_len: int = 64,
    charset: CharsetName = "unicode",
) -> str:
    return "".join(draw_collection_elements(src, min_len, max_len, lambda s: draw_char(s, charset)))


def string(
    min_len: int = 0,
    max_len: int | None = None,
    *,
    charset: CharsetName = "unicode",
) -> Gen[str]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=64)
    get_charset_def(charset)
    return Gen(lambda src: draw_string(src, lo, hi, charset))


def ascii(min_len: int = 0, max_len: int | None = None) -> Gen[str]:
    return string(min_len, max_len, charset="ascii")


def ascii_printable(min_len: int = 0, max_len: int | None = None) -> Gen[str]:
    return string(min_len, max_len, charset="ascii_printable")


def alphanumeric(min_len: int = 0, max_len: int | None = None) -> Gen[str]:
    return string(min_len, max_len, charset="alphanumeric")


def string_of(unit: Gen[str], min_len: int = 0, max_len: int | None = None) -> Gen[str]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=32)
    return Gen(lambda src: "".join(draw_collection_elements(src, lo, hi, unit.draw)))


def draw_bytes(src: ChoiceSource, min_len: int = 0, max_len: int = 64) -> bytes:
    nums = draw_collection_elements(
        src,
        min_len,
        max_len,
        lambda s: draw_int_range(s, 0, 255, 0, BYTE_EDGES),
    )
    return bytes(nums)


def bytes_(min_len: int = 0, max_len: int | None = None) -> Gen[bytes]:
    lo, hi = resolve_bounds(min_len, max_len, default_max=64)
    return Gen(lambda src: draw_bytes(src, lo, hi))
