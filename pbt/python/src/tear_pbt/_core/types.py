from __future__ import annotations

from array import array
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
import re
from typing import Any, Literal

ABI_VERSION: int = 2
ERROR_STATUS: int = 0xFFFF_FFFF
MASK64: int = 0xFFFF_FFFF_FFFF_FFFF
MAX_U32: int = 0xFFFF_FFFF
MAX_TAPE_ATOMS: int = 65_536
MAX_TAPE_SPANS: int = 65_536
TAG_RUN_INDEX: int = 0x5255_4E5F_5345_4544
TAG_TARGET: int = 0x5441_5247_4554
TOKEN_PREFIX: str = "tpbt2_"
TOKEN_PREFIX_V1: str = "tpbt1_"

HealthCheckCode = Literal[
    "FilterTooMuch",
    "DataTooLarge",
    "TooSlow",
    "FlakyFailure",
    "UnexpectedPass",
    "InsufficientCoverage",
]

HEALTH_CHECKS: tuple[HealthCheckCode, ...] = (
    "FilterTooMuch",
    "DataTooLarge",
    "TooSlow",
    "FlakyFailure",
    "UnexpectedPass",
    "InsufficientCoverage",
)

SpanKindName = Literal["arg", "collection", "elem", "alt", "custom"]

_SPAN_KIND_TO_NAME: tuple[SpanKindName, ...] = ("arg", "collection", "elem", "alt", "custom")
_NAME_TO_SPAN_KIND: dict[str, int] = {name: idx for idx, name in enumerate(_SPAN_KIND_TO_NAME)}
_U64_DECIMAL_RE = re.compile(r"^(0|[1-9][0-9]{0,19})$")


class CoreError(ValueError):
    """Raised when a call into tear-pbt-core fails on invalid input or state."""


class TokenDecodeError(ValueError):
    """Raised when a replay token cannot be decoded."""


def assert_u64(value: int, label: str = "u64") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MASK64:
        raise CoreError(f"{label} out of u64 range [0, 2^64 - 1]: {value!r}")
    return value


def assert_u32(value: int, label: str = "u32") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MAX_U32:
        raise CoreError(f"{label} out of u32 range [0, 2^32 - 1]: {value!r}")
    return value


def check_atom(value: int, width: int, shrink_toward: int) -> None:
    assert_u64(width, "atom.width")
    assert_u64(value, "atom.value")
    assert_u64(shrink_toward, "atom.shrink_toward")
    if width >= 1:
        if value >= width:
            raise CoreError(f"atom.value {value} >= width {width}")
        if shrink_toward >= width:
            raise CoreError(f"atom.shrink_toward {shrink_toward} >= width {width}")


def parse_u64_decimal(text: Any, label: str = "u64") -> int:
    if not isinstance(text, str) or _U64_DECIMAL_RE.match(text) is None:
        raise CoreError(f"Invalid {label} decimal string: {text!r}")
    return assert_u64(int(text), label)


class SpanKind(IntEnum):
    ARG = 0
    COLLECTION = 1
    ELEM = 2
    ALT = 3
    CUSTOM = 4

    def to_name(self) -> SpanKindName:
        return _SPAN_KIND_TO_NAME[int(self)]

    @classmethod
    def from_name(cls, name: str) -> SpanKind:
        if not isinstance(name, str) or name not in _NAME_TO_SPAN_KIND:
            raise CoreError(f"Invalid SpanKind name: {name!r}")
        return cls(_NAME_TO_SPAN_KIND[name])


@dataclass(frozen=True, slots=True)
class Atom:
    value: int
    width: int
    shrink_toward: int = 0

    def __post_init__(self) -> None:
        check_atom(self.value, self.width, self.shrink_toward)

    def to_json(self) -> dict[str, str]:
        return {
            "value": str(self.value),
            "width": str(self.width),
            "shrinkToward": str(self.shrink_toward),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Atom:
        return cls(
            value=parse_u64_decimal(data["value"], "atom.value"),
            width=parse_u64_decimal(data["width"], "atom.width"),
            shrink_toward=parse_u64_decimal(data["shrinkToward"], "atom.shrinkToward"),
        )


ChoiceAtom = Atom


@dataclass(frozen=True, slots=True)
class Span:
    kind: SpanKind
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SpanKind):
            try:
                object.__setattr__(self, "kind", SpanKind(self.kind))
            except ValueError as exc:
                raise CoreError(f"Invalid SpanKind value: {self.kind!r}") from exc
        assert_u32(self.start, "span.start")
        assert_u32(self.end, "span.end")
        if self.end < self.start:
            raise CoreError(f"Invalid span bounds [{self.start}, {self.end}]")

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.to_name(),
            "start": self.start,
            "end": self.end,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Span:
        start = data["start"]
        end = data["end"]
        if isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
            raise CoreError(f"Invalid span bounds [{start!r}, {end!r}]")
        return cls(kind=SpanKind.from_name(data["kind"]), start=start, end=end)


@dataclass(slots=True)
class PlainTape:
    atoms: list[Atom] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)

    def clone(self) -> PlainTape:
        return PlainTape(atoms=list(self.atoms), spans=list(self.spans))

    def validate(self) -> None:
        if len(self.atoms) > MAX_TAPE_ATOMS:
            raise CoreError("atom count exceeds MAX_TAPE_ATOMS")
        if len(self.spans) > MAX_TAPE_SPANS:
            raise CoreError("span count exceeds MAX_TAPE_SPANS")
        atom_len = len(self.atoms)
        stack: list[Span] = []
        prev_top_end = 0
        for s in self.spans:
            if s.end < s.start or s.end > atom_len:
                raise CoreError("span out of atom bounds")
            while stack and s.start >= stack[-1].end:
                stack.pop()
            if stack:
                parent = stack[-1]
                if s.start < parent.start or s.end > parent.end:
                    raise CoreError("overlapping non-nested span")
            else:
                if s.start < prev_top_end:
                    raise CoreError("spans not in pre-order")
                prev_top_end = s.end
            stack.append(s)

    def words(self) -> array:
        out = array("Q")
        for a in self.atoms:
            out.append(a.value)
            out.append(a.width)
            out.append(a.shrink_toward)
        return out

    @classmethod
    def from_words(cls, words: Sequence[int], spans: Sequence[Span] = ()) -> PlainTape:
        n = len(words)
        if n % 3 != 0:
            raise CoreError(
                f"A choice tape is whole value, width and shrink-toward word triples; got {n} words"
            )
        atoms = [Atom(words[i], words[i + 1], words[i + 2]) for i in range(0, n, 3)]
        return cls(atoms=atoms, spans=list(spans))

    def to_body_json(self) -> dict[str, Any]:
        return {
            "atoms": [a.to_json() for a in self.atoms],
            "spans": [s.to_json() for s in self.spans],
        }

    def to_json(self) -> dict[str, Any]:
        return {"kind": "plain", **self.to_body_json()}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PlainTape:
        if "kind" in data and data["kind"] != "plain":
            raise TypeError(f"Expected PlainTape kind 'plain', got {data['kind']!r}")
        raw_atoms = data["atoms"]
        raw_spans = data["spans"]
        if len(raw_atoms) > MAX_TAPE_ATOMS:
            raise CoreError("atom count exceeds MAX_TAPE_ATOMS")
        if len(raw_spans) > MAX_TAPE_SPANS:
            raise CoreError("span count exceeds MAX_TAPE_SPANS")
        tape = cls(
            atoms=[Atom.from_json(a) for a in raw_atoms],
            spans=[Span.from_json(s) for s in raw_spans],
        )
        tape.validate()
        return tape


@dataclass(frozen=True, slots=True)
class FailureOrigin:
    property: str
    operator: str
    verdict: str


@dataclass(frozen=True, slots=True)
class FailureDbEntry:
    test_id: str
    origin: FailureOrigin
    token: str
    flaky: bool
    recorded_at: str
    v: int = 1
    test_file: str | None = None
    describe_path: str | None = None


@dataclass(frozen=True, slots=True)
class TokenIdentity:
    id: str
    name: str
    file: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "file": self.file}


@dataclass(frozen=True, slots=True)
class IdentityInput:
    name: str
    file: str | None = None


@dataclass(frozen=True, slots=True)
class DecodedToken:
    version: Literal[1, 2]
    seed: int
    identity: TokenIdentity | None
    tape: PlainTape
    reencoded: str

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "seed": str(self.seed),
            "identity": self.identity.to_json() if self.identity is not None else None,
            "tape": self.tape.to_json(),
        }


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    name: str
    max_runs: int
    target_steps: int
    max_shrink_trials: int
    max_shrink_stalls: int
    slow_case_ms: int | None = None
    total_generation_timeout_ms: int | None = None


@dataclass(frozen=True, slots=True)
class RunConfig:
    test_id: str
    profile: ProfileConfig
    seed: int
    test_file: str | None = None
    replay: str | None = None
    examples: Sequence[bool] = ()
    coverage: Sequence[tuple[str, float]] = ()
    suppressed: Collection[str] = ()
    show_stats: bool = False


@dataclass(frozen=True, slots=True)
class ExampleTrial:
    index: int


@dataclass(frozen=True, slots=True)
class ExploreTrial:
    seed: int
    words: tuple[int, ...]
    next_state: int


@dataclass(frozen=True, slots=True)
class ReplayTrial:
    atoms: tuple[int, ...]
    fallback: int | None


TrialCase = ExampleTrial | ExploreTrial | ReplayTrial


@dataclass(frozen=True, slots=True)
class OutcomePassed:
    pass


@dataclass(frozen=True, slots=True)
class OutcomeRejected:
    pass


@dataclass(frozen=True, slots=True)
class OutcomeUsage:
    message: str


@dataclass(frozen=True, slots=True)
class OutcomeFailed:
    origin: FailureOrigin
    message: str
    value: int


@dataclass(frozen=True, slots=True)
class OutcomeFiltered:
    pass


@dataclass(frozen=True, slots=True)
class OutcomeTooLarge:
    pass


TrialOutcome = (
    OutcomePassed
    | OutcomeRejected
    | OutcomeUsage
    | OutcomeFailed
    | OutcomeFiltered
    | OutcomeTooLarge
)


@dataclass(frozen=True, slots=True)
class TrialReport:
    outcome: TrialOutcome
    words: Sequence[int] = ()
    spans: Sequence[Span] = ()
    labels: Sequence[str] = ()
    events: Sequence[tuple[str, str]] = ()
    targets: Sequence[tuple[str, float]] = ()
    started_ms: int = 0
    ended_ms: int = 0


@dataclass(frozen=True, slots=True)
class StatisticsEntry:
    category: str
    tag: str
    runs: int
    hits: int


@dataclass(frozen=True, slots=True)
class TargetBest:
    label: str
    score: float


@dataclass(frozen=True, slots=True)
class CoverageEntry:
    label: str
    min_percent: float
    runs: int
    percent: float
    status: str


@dataclass(frozen=True, slots=True)
class SecondaryFailure:
    origin: FailureOrigin
    message: str
    value: int
    token: str


@dataclass(frozen=True, slots=True)
class CoreFailure:
    kind: Literal["property", "health", "usage"]
    example: int | None
    label: str
    message: str
    seed: int
    origin: FailureOrigin | None
    value: int | None
    initial_atoms: int
    minimal_atoms: int
    shrink_trials: int
    shrink_elapsed_ms: int
    token: str | None
    secondary: list[SecondaryFailure]
    saved_to: str | None
    stats_table: str | None


@dataclass(frozen=True, slots=True)
class RunResult:
    seed: int
    runs: int
    rejected: int
    statistics: list[StatisticsEntry]
    targets: list[TargetBest]
    coverage: list[CoverageEntry]
    failure: CoreFailure | None


@dataclass(frozen=True, slots=True)
class NeedTrial:
    case: TrialCase


@dataclass(frozen=True, slots=True)
class NeedLoadFailures:
    pass


@dataclass(frozen=True, slots=True)
class NeedSaveFailures:
    entries: list[FailureDbEntry]


@dataclass(frozen=True, slots=True)
class NeedTimestamp:
    pass


@dataclass(frozen=True, slots=True)
class NeedWarn:
    text: str


@dataclass(frozen=True, slots=True)
class NeedPrint:
    text: str


@dataclass(frozen=True, slots=True)
class NeedDone:
    result: RunResult


Need = (
    NeedTrial
    | NeedLoadFailures
    | NeedSaveFailures
    | NeedTimestamp
    | NeedWarn
    | NeedPrint
    | NeedDone
)


@dataclass(frozen=True, slots=True)
class ReplyTrial:
    trial: TrialReport


@dataclass(frozen=True, slots=True)
class ReplyFailures:
    entries: Sequence[FailureDbEntry] | None


@dataclass(frozen=True, slots=True)
class ReplySaved:
    path: str | None


@dataclass(frozen=True, slots=True)
class ReplyTimestamp:
    iso: str


@dataclass(frozen=True, slots=True)
class ReplyDone:
    pass


Reply = ReplyTrial | ReplyFailures | ReplySaved | ReplyTimestamp | ReplyDone
