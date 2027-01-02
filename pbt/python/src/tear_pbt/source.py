from __future__ import annotations

from array import array
from collections.abc import Sequence

from tear_pbt._core import (
    MASK64,
    MAX_TAPE_ATOMS,
    MAX_TAPE_SPANS,
    TAG_RUN_INDEX,
    TAG_TARGET,
    Atom,
    ChoiceAtom,
    ChoiceRng,
    PlainTape,
    PrngStream,
    Span,
    SpanKind,
    replay_clamp,
)


class DrawAborted(Exception):
    kind: str = "aborted"


class FilterRejected(DrawAborted):
    kind: str = "filter_rejected"

    def __init__(self, message: str = "Trial rejected by assume/filter") -> None:
        super().__init__(message)


class DataTooLarge(DrawAborted):
    kind: str = "data_too_large"

    def __init__(self, message: str = "Choice tape limit exceeded") -> None:
        super().__init__(message)


class SpanError(ValueError):
    pass


class ReplayMismatch(ValueError):
    pass


def _assert_u64(value: int, label: str = "u64") -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MASK64:
        raise ValueError(f"{label} out of u64 range [0, 2^64 - 1]: {value!r}")


def _check_atom(value: int, width: int, shrink_toward: int) -> None:
    _assert_u64(width, "width")
    _assert_u64(value, "atom.value")
    _assert_u64(shrink_toward, "shrink_toward")
    if width != 0 and (value >= width or shrink_toward >= width):
        raise ValueError(
            f"atom value {value} or shrink_toward {shrink_toward} >= width {width}"
        )


def _to_word_triples(tape: PlainTape | Sequence[int]) -> array[int]:
    if isinstance(tape, PlainTape):
        return tape.words()
    if len(tape) % 3 != 0:
        raise ValueError(
            f"A choice tape is whole value, width and shrink-toward word triples; got {len(tape)} words"
        )
    words = array("Q")
    for i in range(0, len(tape), 3):
        v = tape[i]
        w = tape[i + 1]
        z = tape[i + 2]
        _check_atom(v, w, z)
        words.append(v)
        words.append(w)
        words.append(z)
    return words


def same_choices(a: Sequence[int], b: Sequence[int]) -> bool:
    if len(a) != len(b):
        return False
    if isinstance(a, array) and isinstance(b, array):
        return a == b
    return all(x == y for x, y in zip(a, b, strict=True))


def replay_tape_mismatch(expected_words: Sequence[int], drawn_words: Sequence[int]) -> str | None:
    expected_atoms = len(expected_words) // 3
    drawn_atoms = len(drawn_words) // 3
    shared = min(expected_atoms, drawn_atoms)
    for i in range(shared):
        off = 3 * i
        aw, az = expected_words[off + 1], expected_words[off + 2]
        bw, bz = drawn_words[off + 1], drawn_words[off + 2]
        if aw != bw or az != bz:
            return (
                f"this token doesn't match this property: choice {i} is {aw} wide and shrinks "
                f"toward {az}, but the property drew width {bw} shrinking toward {bz} "
                f"(the generators changed since the token was recorded, or the token belongs to another property)"
            )
    if drawn_atoms > expected_atoms:
        return (
            f"this token doesn't match this property: the token's tape ends after "
            f"{expected_atoms} choice(s), but the property drew {drawn_atoms}"
        )
    if drawn_atoms < expected_atoms:
        return (
            f"this token doesn't match this property: the property drew {drawn_atoms} "
            f"of the token's {expected_atoms} choice(s)"
        )
    return None


class ChoiceSource:
    __slots__ = (
        "_rng",
        "_replay",
        "_fallback",
        "_bias_enabled",
        "_max_atoms",
        "_max_spans",
        "_strict",
        "_pos",
        "_words",
        "_count",
        "_spans",
        "_open_spans",
        "labels",
    )

    def __init__(
        self,
        *,
        rng: PrngStream | None = None,
        replay: array[int] | None = None,
        fallback: PrngStream | None = None,
        bias_enabled: bool = True,
        max_atoms: int = MAX_TAPE_ATOMS,
        max_spans: int = MAX_TAPE_SPANS,
        strict: bool = False,
    ) -> None:
        if rng is None and replay is None:
            raise ValueError("ChoiceSource requires either rng or replay")
        if rng is not None and replay is not None:
            raise ValueError("ChoiceSource cannot take both rng and replay")
        if isinstance(max_atoms, bool) or not isinstance(max_atoms, int) or max_atoms < 0:
            raise ValueError(f"max_atoms must be a non-negative integer, got {max_atoms!r}")
        if isinstance(max_spans, bool) or not isinstance(max_spans, int) or max_spans < 0:
            raise ValueError(f"max_spans must be a non-negative integer, got {max_spans!r}")
        self._rng = rng
        self._replay = replay
        self._fallback = fallback
        self._bias_enabled = bool(bias_enabled) and rng is not None
        self._max_atoms = max_atoms
        self._max_spans = max_spans
        self._strict = bool(strict) and replay is not None
        self._pos = 0
        self._words: array[int] = array("Q")
        self._count = 0
        self._spans: list[Span] = []
        self._open_spans: list[list[int]] = []
        self.labels: list[str] = []

    @classmethod
    def for_exploration(
        cls,
        seed: int | PrngStream,
        *,
        bias_enabled: bool = True,
        max_atoms: int = MAX_TAPE_ATOMS,
        max_spans: int = MAX_TAPE_SPANS,
    ) -> ChoiceSource:
        rng = seed if isinstance(seed, PrngStream) else PrngStream(seed)
        return cls(
            rng=rng,
            bias_enabled=bias_enabled,
            max_atoms=max_atoms,
            max_spans=max_spans,
        )

    @classmethod
    def for_replay(
        cls,
        tape: PlainTape | Sequence[int],
        *,
        fallback: PrngStream | int | None = None,
        max_atoms: int = MAX_TAPE_ATOMS,
        max_spans: int = MAX_TAPE_SPANS,
        strict: bool = False,
    ) -> ChoiceSource:
        words = _to_word_triples(tape)
        if isinstance(fallback, int) and not isinstance(fallback, bool):
            fb: PrngStream | None = PrngStream(fallback)
        else:
            fb = fallback
        return cls(
            replay=words,
            fallback=fb,
            bias_enabled=False,
            max_atoms=max_atoms,
            max_spans=max_spans,
            strict=strict,
        )

    @property
    def rng(self) -> PrngStream | None:
        return self._rng

    @property
    def is_exploring(self) -> bool:
        return self._rng is not None

    @property
    def bias_enabled(self) -> bool:
        return self._bias_enabled

    @bias_enabled.setter
    def bias_enabled(self, enabled: bool) -> None:
        self._bias_enabled = bool(enabled) and self._rng is not None

    @property
    def max_atoms(self) -> int:
        return self._max_atoms

    @property
    def max_spans(self) -> int:
        return self._max_spans

    @property
    def atom_count(self) -> int:
        return self._count

    @property
    def span_count(self) -> int:
        return len(self._spans)

    def push_label(self, name: str) -> None:
        self.labels.append(name)

    def truncate_labels(self, mark: int) -> None:
        del self.labels[mark:]

    def below(self, width: int) -> int:
        if self._rng is None:
            raise RuntimeError("below() is only available in exploration mode")
        return self._rng.below(width)

    def chance(self, p: float) -> bool:
        if self._rng is None:
            raise RuntimeError("chance() is only available in exploration mode")
        return self._rng.chance(p)

    def weighted_index(self, weights: Sequence[int]) -> int:
        if self._rng is None:
            raise RuntimeError("weighted_index() is only available in exploration mode")
        return self._rng.weighted_index(weights)

    def begin_span(self, kind: SpanKind) -> int:
        if len(self._spans) >= self._max_spans:
            raise DataTooLarge(f"Tape span limit ({self._max_spans}) exceeded")
        handle = len(self._open_spans)
        idx = len(self._spans)
        start = self._count
        self._spans.append(Span(kind, start, start))
        self._open_spans.append([idx, int(kind), start])
        return handle

    def insert_open_span_at(self, idx: int, kind: SpanKind, start: int) -> int:
        if idx < 0 or idx > len(self._spans):
            raise SpanError(f"Invalid reserved span index {idx} for {len(self._spans)} spans")
        if len(self._spans) >= self._max_spans:
            raise DataTooLarge(f"Tape span limit ({self._max_spans}) exceeded")
        for open_entry in self._open_spans:
            if open_entry[0] >= idx:
                open_entry[0] += 1
        self._spans.insert(idx, Span(kind, start, start))
        handle = len(self._open_spans)
        self._open_spans.append([idx, int(kind), start])
        return handle

    def end_span(self, handle: int) -> None:
        depth = len(self._open_spans) - 1
        if depth < 0:
            raise SpanError("end_span called with no open spans")
        if depth != handle:
            raise SpanError(f"Mismatched end_span handle: expected {depth}, got {handle}")
        idx, kind_val, start = self._open_spans.pop()
        self._spans[idx] = Span(SpanKind(kind_val), start, self._count)

    def draw_atom(self, width: int, shrink_toward: int = 0) -> int:
        _check_atom(shrink_toward, width, shrink_toward)
        if self._count >= self._max_atoms:
            raise DataTooLarge(f"Tape atom limit ({self._max_atoms}) exceeded")
        if self._replay is not None:
            at = 3 * self._pos
            if at < len(self._replay):
                self._pos += 1
                v = self._replay[at]
                w = self._replay[at + 1]
                z = self._replay[at + 2]
                if w == width and z == shrink_toward:
                    value = v
                elif self._strict:
                    idx = self._pos - 1
                    raise ReplayMismatch(
                        f"this token doesn't match this property: choice {idx} is {w} wide and "
                        f"shrinks toward {z}, but the property drew width {width} shrinking toward "
                        f"{shrink_toward} (the generators changed since the token was recorded, "
                        f"or the token belongs to another property)"
                    )
                else:
                    value = replay_clamp(v, w, z, width, shrink_toward)
            elif self._strict:
                expected = len(self._replay) // 3
                raise ReplayMismatch(
                    f"this token doesn't match this property: the token's tape ends after "
                    f"{expected} choice(s), but the property drew {self._count + 1}"
                )
            elif self._fallback is not None:
                value = self._fallback.below(width)
            else:
                value = shrink_toward
        else:
            assert self._rng is not None
            value = self._rng.below(width)
        self._words.append(value)
        self._words.append(width)
        self._words.append(shrink_toward)
        self._count += 1
        return value

    def record_explored_atom(self, value: int, width: int, shrink_toward: int = 0) -> int:
        _check_atom(value, width, shrink_toward)
        if self._count >= self._max_atoms:
            raise DataTooLarge(f"Tape atom limit ({self._max_atoms}) exceeded")
        self._words.append(value)
        self._words.append(width)
        self._words.append(shrink_toward)
        self._count += 1
        return value

    def verify_replay_complete(self) -> None:
        if self._replay is None:
            return
        mismatch = replay_tape_mismatch(self._replay, self._words)
        if mismatch is not None:
            raise ReplayMismatch(mismatch)

    def words(self) -> array[int]:
        return array("Q", self._words)

    def spans(self) -> list[Span]:
        return list(self._spans)

    @property
    def output(self) -> PlainTape:
        atoms = [
            Atom(self._words[3 * i], self._words[3 * i + 1], self._words[3 * i + 2])
            for i in range(self._count)
        ]
        return PlainTape(atoms=atoms, spans=list(self._spans))

    def finish(self) -> PlainTape:
        if self._open_spans:
            raise SpanError(f"{len(self._open_spans)} unclosed span(s) remaining on ChoiceSource")
        if self._strict:
            self.verify_replay_complete()
        return self.output


__all__ = [
    "Atom",
    "ChoiceAtom",
    "ChoiceRng",
    "ChoiceSource",
    "DataTooLarge",
    "DrawAborted",
    "FilterRejected",
    "MASK64",
    "MAX_TAPE_ATOMS",
    "MAX_TAPE_SPANS",
    "PlainTape",
    "PrngStream",
    "ReplayMismatch",
    "Span",
    "SpanError",
    "SpanKind",
    "TAG_RUN_INDEX",
    "TAG_TARGET",
    "replay_tape_mismatch",
    "same_choices",
]
