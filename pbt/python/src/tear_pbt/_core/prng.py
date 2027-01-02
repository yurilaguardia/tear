from __future__ import annotations

from collections.abc import Sequence
import math

from .lib import get_core
from .types import MASK64, CoreError, assert_u32, assert_u64, check_atom

_CHANCE_SCALE = 1 << 53
_CHANCE_SCALE_FLOAT = float(_CHANCE_SCALE)
_FIRST_CHUNK = 8
_MAX_CHUNK = 1024
_TWO_64 = 1 << 64


def prng_fill(state: int, count: int) -> tuple[tuple[int, ...], int]:
    assert_u64(state, "state")
    assert_u32(count, "count")
    core = get_core()
    next_state = int(core.raw.tear_pbt_prng_fill(state, count))
    words = core.receive_words()
    if len(words) != count:
        raise CoreError(core.last_message() or f"prng_fill failed for count={count}")
    return words, next_state


def prng_skip(state: int, n: int) -> int:
    assert_u64(state, "state")
    assert_u64(n, "n")
    return int(get_core().raw.tear_pbt_prng_skip(state, n))


def derive_subseed(base_seed: int, index: int, stream_tag: int) -> int:
    assert_u64(base_seed, "base_seed")
    assert_u64(index, "index")
    assert_u64(stream_tag, "stream_tag")
    return int(get_core().raw.tear_pbt_derive_subseed(base_seed, index, stream_tag))


def mix64(x: int) -> int:
    assert_u64(x, "x")
    return int(get_core().raw.tear_pbt_mix(x))


mix = mix64


def rank_of(value: int, width: int, toward: int = 0) -> int:
    check_atom(value, width, toward)
    return int(get_core().raw.tear_pbt_rank_of(value, width, toward))


def value_of_rank(rank: int, width: int, toward: int = 0) -> int:
    assert_u64(rank, "rank")
    check_atom(toward, width, toward)
    if width != 0 and rank >= width:
        raise CoreError(f"rank {rank} outside width {width}")
    return int(get_core().raw.tear_pbt_value_of_rank(rank, width, toward))


def replay_clamp(value: int, width: int, toward: int, new_width: int, new_toward: int) -> int:
    check_atom(value, width, toward)
    check_atom(new_toward, new_width, new_toward)
    return int(get_core().raw.tear_pbt_replay_clamp(value, width, toward, new_width, new_toward))


class PrngStream:
    __slots__ = ("start", "_next", "_buf", "_pos", "_chunk", "_consumed")

    def __init__(
        self,
        state: int,
        words: Sequence[int] | None = None,
        next_state: int | None = None,
    ) -> None:
        assert_u64(state, "seed")
        self.start: int = state
        if next_state is not None:
            assert_u64(next_state, "next_state")
            self._next: int = next_state
        else:
            self._next = state
        self._buf: tuple[int, ...] = tuple(words) if words is not None else ()
        self._pos: int = 0
        self._chunk: int = _FIRST_CHUNK
        self._consumed: int = 0

    @property
    def state(self) -> int:
        return prng_skip(self.start, self._consumed)

    def next_u64(self) -> int:
        if self._pos == len(self._buf):
            self._buf, self._next = prng_fill(self._next, self._chunk)
            self._pos = 0
            self._chunk = min(self._chunk * 4, _MAX_CHUNK)
        val = self._buf[self._pos]
        self._pos += 1
        self._consumed += 1
        return val

    def below(self, width: int) -> int:
        assert_u64(width, "width")
        if width == 0:
            return self.next_u64()
        if width == 1:
            return 0
        threshold = (_TWO_64 - width) % width
        while True:
            x = self.next_u64()
            if x >= threshold:
                return x % width

    def chance(self, p: float) -> bool:
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise CoreError(f"chance probability p must be a float, got {p!r}")
        pf = float(p)
        if math.isnan(pf):
            raise CoreError("chance probability p must not be NaN")
        if pf <= 0.0:
            return False
        if pf >= 1.0:
            return True
        return float(self.below(_CHANCE_SCALE)) < pf * _CHANCE_SCALE_FLOAT

    def weighted_index(self, weights: Sequence[int]) -> int:
        if len(weights) == 0:
            raise CoreError("weighted_index requires at least one weight")
        total = 0
        for w in weights:
            if isinstance(w, bool) or not isinstance(w, int) or w < 0:
                raise CoreError(f"weighted_index weight must be a non-negative int: {w!r}")
            total += w
        if total < 1 or total > MASK64:
            raise CoreError(f"weighted_index total weight must be in [1, 2^64 - 1], got {total}")
        ticket = self.below(total)
        for idx, w in enumerate(weights):
            if ticket < w:
                return idx
            ticket -= w
        return len(weights) - 1


ChoiceRng = PrngStream
