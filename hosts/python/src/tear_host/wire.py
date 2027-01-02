"""Host protocol v4 wire types, strict codecs, and frame chunking/reassembly."""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Final, Sequence

from .json_codec import (
    DEFAULT_MAX_DEPTH,
    U64_MAX,
    JsonCodecError,
    JsonDepthError,
    JsonValue,
    encode_json,
    format_decimal_u64,
    json_depth,
    parse_decimal_u64,
    parse_json,
    validate_json_value,
)

PROTOCOL_VERSION: Final[int] = 4
MAX_ID: Final[int] = (1 << 53) - 1
DEFAULT_MAX_FRAME_BYTES: Final[int] = 1 << 20
DEFAULT_MAX_REASSEMBLED_BYTES: Final[int] = 64 << 20
MAX_CHUNKS_PER_FRAME: Final[int] = 4096
MAX_IN_FLIGHT_STREAMS: Final[int] = 16
MAX_LABELS_PER_CHECK: Final[int] = 64
MAX_LABEL_TAG_BYTES: Final[int] = 1024
MAX_LABEL_CATEGORY_BYTES: Final[int] = 256
MAX_PCT_DEPTH: Final[int] = 1024
MAX_U32: Final[int] = (1 << 32) - 1

_BASE64_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)
_ASCII_WHITESPACE = b" \t\n\r\x0b\x0c"
_CHUNK_OVERHEAD = 128


class _UnsetType:
    """Sentinel distinguishing an omitted optional JSON field from explicit None/null."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Final[_UnsetType] = _UnsetType()
UnsetType = _UnsetType

HeaderValue = str | list[str]


@dataclass(frozen=True, slots=True)
class Limits:
    """Wire frame byte and JSON nesting limits."""

    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
    max_depth: int = DEFAULT_MAX_DEPTH


class ProtocolErrorKind(str, Enum):
    """Protocol-level decoding and framing error kinds."""

    FRAME_TOO_LARGE = "frame_too_large"
    FRAME_TOO_DEEP = "frame_too_deep"
    MALFORMED = "malformed"
    STRAY_OUTPUT = "stray_output"


class ProtocolError(Exception):
    """Error raised on malformed, oversized, over-deep, or stray protocol frames."""

    def __init__(
        self,
        kind: ProtocolErrorKind,
        message: str,
        *,
        bytes_len: int | None = None,
        limit: int | None = None,
        snippet: str | None = None,
    ) -> None:
        self.kind = kind
        self.message = message
        self.bytes = bytes_len
        self.limit = limit
        self.snippet = snippet
        super().__init__(self._format())

    def _format(self) -> str:
        if self.kind is ProtocolErrorKind.FRAME_TOO_LARGE:
            return f"frame too large: {self.bytes} bytes exceeds limit {self.limit}"
        if self.kind is ProtocolErrorKind.FRAME_TOO_DEEP:
            return f"frame too deep: nesting exceeds limit {self.limit}"
        if self.kind is ProtocolErrorKind.STRAY_OUTPUT:
            return f"stray output on the protocol channel: {self.snippet!r}"
        return f"malformed frame: {self.message}"

    @classmethod
    def frame_too_large(cls, bytes_len: int, limit: int) -> ProtocolError:
        return cls(
            ProtocolErrorKind.FRAME_TOO_LARGE,
            f"{bytes_len} bytes exceeds limit {limit}",
            bytes_len=bytes_len,
            limit=limit,
        )

    @classmethod
    def frame_too_deep(cls, limit: int) -> ProtocolError:
        return cls(
            ProtocolErrorKind.FRAME_TOO_DEEP,
            f"nesting exceeds limit {limit}",
            limit=limit,
        )

    @classmethod
    def malformed(cls, message: str) -> ProtocolError:
        return cls(ProtocolErrorKind.MALFORMED, message)

    @classmethod
    def stray_output(cls, snippet: str) -> ProtocolError:
        return cls(ProtocolErrorKind.STRAY_OUTPUT, snippet, snippet=snippet)


class ErrorKind(str, Enum):
    """All 10 host reply error kinds defined by protocol v4."""

    DEFECT = "defect"
    SETTLE_DID_WORK = "settle-did-work"
    NO_QUIET = "no-quiet"
    UNKNOWN_NODE = "unknown-node"
    NOT_OPEN = "not-open"
    UNHOOKED_TRAFFIC = "unhooked-traffic"
    UNHOOKED_TIME = "unhooked-time"
    WEBGPU_REFUSED = "webgpu-refused"
    PROTOCOL = "protocol"
    ASSERT = "assert"


class ScheduleKind(str, Enum):
    """In-process scheduling strategy kinds."""

    RANDOM = "random"
    PCT = "pct"


# ---------------------------------------------------------------------------
# Handshake (Hello)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hello:
    """Handshake line sent by a dialing host on TEAR_SOCKET."""

    name: str = "main"
    token: str | None = None
    v: int = PROTOCOL_VERSION
    hello: str = "host"

    @classmethod
    def host(cls, name: str = "main", token: str | None = None) -> Hello:
        return cls(name=name, token=token, v=PROTOCOL_VERSION, hello="host")


def encode_hello(hello: Hello) -> bytes:
    """Encode a Hello line ending in '\\n'."""
    if isinstance(hello.v, bool) or not isinstance(hello.v, int) or hello.v != PROTOCOL_VERSION:
        raise ProtocolError.malformed(
            f"hello for protocol version {hello.v}, expected {PROTOCOL_VERSION}"
        )
    if not isinstance(hello.hello, str) or hello.hello != "host":
        raise ProtocolError.malformed(f"hello from a {hello.hello!r}, expected a host")
    if not isinstance(hello.name, str):
        raise ProtocolError.malformed("hello: 'name' must be a string")
    payload: dict[str, Any] = {
        "v": hello.v,
        "hello": hello.hello,
        "name": hello.name,
    }
    if hello.token is not None:
        if not isinstance(hello.token, str) or not hello.token:
            raise ProtocolError.malformed("hello: 'token' must be a non-empty string")
        payload["token"] = hello.token
    return (_encode_checked(payload) + "\n").encode("utf-8")


def decode_hello(line: bytes | str) -> Hello:
    """Strictly decode a Hello line."""
    obj = _parse_object_line(line, max_depth=DEFAULT_MAX_DEPTH, context="invalid hello")
    _check_allowed_keys(obj, {"v", "hello", "name", "token"}, "hello")
    v = _req_int(obj, "v", "hello", 0, MAX_U32)
    if v != PROTOCOL_VERSION:
        raise ProtocolError.malformed(
            f"hello for protocol version {v}, expected {PROTOCOL_VERSION}"
        )
    role = _req_str(obj, "hello", "hello")
    if role != "host":
        raise ProtocolError.malformed(f"hello from a {role!r}, expected a host")
    name = _req_str(obj, "name", "hello")
    token: str | None = None
    if "token" in obj:
        token = _req_non_empty_str(obj, "token", "hello")
    return Hello(name=name, token=token, v=v, hello=role)


# ---------------------------------------------------------------------------
# Labels and Coverage
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Label:
    """One label collected in check/open; category is omitted for default 'events'."""

    tag: str
    category: str | None = None

    @classmethod
    def event(cls, tag: str) -> Label:
        return cls(tag=tag, category=None)

    @classmethod
    def in_category(cls, category: str, tag: str) -> Label:
        return cls(tag=tag, category=None if category == "events" else category)

    @property
    def category_name(self) -> str:
        return self.category if self.category is not None else "events"

    def validate(self) -> None:
        if not isinstance(self.tag, str) or not self.tag or len(self.tag.encode("utf-8")) > MAX_LABEL_TAG_BYTES:
            raise ProtocolError.malformed(
                f"reply: a label's 'tag' must be a non-empty string up to {MAX_LABEL_TAG_BYTES} bytes"
            )
        if self.category is not None:
            if (
                not isinstance(self.category, str)
                or not self.category
                or len(self.category.encode("utf-8")) > MAX_LABEL_CATEGORY_BYTES
            ):
                raise ProtocolError.malformed(
                    f"reply: a label's 'category' must be a non-empty string up to {MAX_LABEL_CATEGORY_BYTES} bytes"
                )
            if self.category == "events":
                raise ProtocolError.malformed(
                    "reply: a label's 'category' must be omitted for 'events'"
                )


def check_labels(labels: Sequence[Label]) -> None:
    """Validate up to 64 unique labels."""
    if len(labels) > MAX_LABELS_PER_CHECK:
        raise ProtocolError.malformed(f"reply: more than {MAX_LABELS_PER_CHECK} labels")
    seen: set[tuple[str, str]] = set()
    for label in labels:
        if not isinstance(label, Label):
            raise ProtocolError.malformed("reply: each label must be a Label")
        label.validate()
        key = (label.category_name, label.tag)
        if key in seen:
            raise ProtocolError.malformed(f"reply: label {label.tag!r} is given twice")
        seen.add(key)


def check_reply_labels(op: str, reply: Reply) -> None:
    """Verify labels are only present on a successful check or open reply."""
    if not reply.labels:
        return
    if op not in ("check", "open"):
        raise ProtocolError.malformed(
            f"reply: 'labels' is only allowed on a check or open reply, not {op}"
        )
    if not reply.ok:
        raise ProtocolError.malformed("reply: a failed reply has no 'labels'")
    check_labels(reply.labels)


@dataclass(frozen=True, slots=True)
class CoverRequirement:
    """Declared coverage requirement on a test (TestInfo.cover)."""

    label: str
    min_percent: float

    def validate(self) -> None:
        if (
            not isinstance(self.label, str)
            or not self.label
            or len(self.label.encode("utf-8")) > MAX_LABEL_TAG_BYTES
        ):
            raise ProtocolError.malformed(
                f"describe result: a cover 'label' must be a non-empty string up to {MAX_LABEL_TAG_BYTES} bytes"
            )
        if isinstance(self.min_percent, bool) or not isinstance(self.min_percent, (int, float)):
            raise ProtocolError.malformed(
                "describe result: a cover 'minPercent' must be a finite number from 0 to 100"
            )
        val = float(self.min_percent)
        if not math.isfinite(val) or val < 0.0 or val > 100.0:
            raise ProtocolError.malformed(
                "describe result: a cover 'minPercent' must be a finite number from 0 to 100"
            )
        if val == 0.0 and math.copysign(1.0, val) < 0.0:
            raise ProtocolError.malformed(
                "describe result: a cover 'minPercent' must not be negative zero"
            )


def check_cover(cover: Sequence[CoverRequirement]) -> None:
    """Validate test coverage requirements for uniqueness and bounds."""
    seen: set[str] = set()
    for req in cover:
        if not isinstance(req, CoverRequirement):
            raise ProtocolError.malformed(
                "describe result: each cover item must be a CoverRequirement"
            )
        req.validate()
        if req.label in seen:
            raise ProtocolError.malformed(
                f"describe result: cover label {req.label!r} is given twice"
            )
        seen.add(req.label)


# ---------------------------------------------------------------------------
# TestInfo, OpenCall, ChoiceWire, Command, FailureWire, ReplyError
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TestInfo:
    """Metadata for one test served by a host (describe result)."""

    __test__: ClassVar[bool] = False

    id: str
    hosts: list[str]
    description: str | None = None
    max_steps: int | None = None
    bug: str | None = None
    services: list[str] | None = None
    concurrency: int | None = None
    allow_pending: bool | None = None
    processes: int | None = None
    cover: list[CoverRequirement] | None = None

    def process_count(self) -> int:
        if self.processes is None:
            return 1
        return max(1, self.processes)


@dataclass(slots=True)
class DescribeResult:
    """Result payload for a describe reply."""

    tests: list[TestInfo]


@dataclass(slots=True)
class ExactChoiceWire:
    """A weighted choice offering an exact JSON action."""

    action: JsonValue
    weight: int | None = None


@dataclass(slots=True)
class GeneratedChoiceWire:
    """A weighted choice offering a named generator description."""

    name: str
    gen: dict[str, JsonValue]
    weight: int | None = None


ChoiceWire = ExactChoiceWire | GeneratedChoiceWire


@dataclass(slots=True)
class ChoicesResult:
    """Result payload for a choices reply."""

    choices: list[ChoiceWire]


@dataclass(slots=True)
class OpenCall:
    """An open stand-in service call passed to choices, check, and reply."""

    id: str
    service: str
    method: str
    path: str
    headers: dict[str, HeaderValue]
    body: JsonValue
    started: bool


@dataclass(slots=True)
class SendCommand:
    """Route an action to another host."""

    host: str
    action: JsonValue
    id: str


@dataclass(slots=True)
class ServiceReplyCommand:
    """Answer an open stand-in service call with one part."""

    service: str
    call: str
    part: JsonValue


@dataclass(slots=True)
class EnvCommand:
    """Perform an environment change ({kind, ...})."""

    action: dict[str, JsonValue]


Command = SendCommand | ServiceReplyCommand | EnvCommand


@dataclass(slots=True)
class FailureWire:
    """Structured test assertion failure."""

    message: str
    name: str | None = None
    expected: JsonValue | UnsetType = UNSET
    observed: JsonValue | UnsetType = UNSET
    pattern: JsonValue | UnsetType = UNSET
    known_bug: bool = False
    issue: str | None = None


@dataclass(slots=True)
class ReplyError:
    """Error object carried on ok=False replies."""

    kind: ErrorKind
    message: str
    stack: str | None = None
    phase: str | None = None
    failure: FailureWire | None = None


@dataclass(slots=True)
class Event:
    """History entry recorded by a node in virtual time."""

    node: str
    name: str
    t_ns: int
    data: JsonValue | UnsetType = UNSET


@dataclass(slots=True)
class DoneEntry:
    """Completion of a previously pending act."""

    id: int
    result: JsonValue | UnsetType = UNSET
    error: str | None = None
    stack: str | None = None

    @classmethod
    def from_result(cls, id: int, result: JsonValue) -> DoneEntry:
        return cls(id=id, result=result)

    @classmethod
    def from_error(cls, id: int, error: str, stack: str | None = None) -> DoneEntry:
        return cls(id=id, error=error, stack=stack)


@dataclass(frozen=True, slots=True)
class NodeInfo:
    """A node dynamically created by the host during a request."""

    name: str


# ---------------------------------------------------------------------------
# Schedules and Decisions
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ReplayDecision:
    """One recorded scheduling deviation for replay."""

    at: int
    pick: int
    among: list[str] | None = None
    nth: int | None = None


@dataclass(slots=True)
class StrategySchedule:
    """Strategy-based host schedule (random or pct)."""

    strategy: ScheduleKind
    seed: int
    depth: int | None = None
    points: int | None = None
    calls: int | None = None


@dataclass(slots=True)
class ReplaySchedule:
    """Replay-based host schedule."""

    replay: list[ReplayDecision] = field(default_factory=list)
    calls: int | None = None

    @classmethod
    def default_order(cls) -> ReplaySchedule:
        return cls(replay=[], calls=None)


Schedule = StrategySchedule | ReplaySchedule


@dataclass(slots=True)
class StepSchedules:
    """Per-stream schedules carried on act and turn requests."""

    platform: Schedule | None = None
    runtime: Schedule | None = None
    db: Schedule | None = None


@dataclass(slots=True)
class ScheduleDecision:
    """One scheduling choice point reported by a host."""

    pick: int
    runnable: list[str]


@dataclass(slots=True)
class ScheduleLog:
    """Decisions, labels, and forced point count for one schedule stream."""

    decisions: list[ScheduleDecision] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    forced: int = 0

    def is_empty(self) -> bool:
        return not self.decisions and self.forced == 0 and not self.labels


@dataclass(slots=True)
class StreamDecisions:
    """Decisions across platform, runtime, and optional db streams."""

    platform: ScheduleLog = field(default_factory=ScheduleLog)
    runtime: ScheduleLog = field(default_factory=ScheduleLog)
    db: ScheduleLog = field(default_factory=ScheduleLog)


# ---------------------------------------------------------------------------
# Requests (10 ops)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DescribeRequest:
    op: str = field(default="describe", init=False)


@dataclass(slots=True)
class OpenRequest:
    seed: int
    now_ns: int
    nodes: list[str]
    urls: dict[str, str]
    data_dir: str
    bug: str | None = None
    restart: bool = False
    shared_dir: str | None = None
    record_dir: str | None = None
    test: str | None = None
    op: str = field(default="open", init=False)


@dataclass(slots=True)
class ChoicesRequest:
    now_ns: int
    calls: list[OpenCall]
    op: str = field(default="choices", init=False)


@dataclass(slots=True)
class ActRequest:
    node: str
    now_ns: int
    action: JsonValue
    schedules: StepSchedules = field(default_factory=StepSchedules)
    op: str = field(default="act", init=False)


@dataclass(slots=True)
class CheckRequest:
    now_ns: int
    calls: list[OpenCall]
    op: str = field(default="check", init=False)


@dataclass(slots=True)
class ReplyRequest:
    node: str
    now_ns: int
    calls: list[OpenCall]
    op: str = field(default="reply", init=False)


@dataclass(slots=True)
class TurnRequest:
    node: str
    now_ns: int
    schedules: StepSchedules = field(default_factory=StepSchedules)
    deliver: JsonValue | UnsetType = UNSET
    timers: bool = False
    op: str = field(default="turn", init=False)


@dataclass(slots=True)
class SettleRequest:
    node: str
    now_ns: int
    op: str = field(default="settle", init=False)


@dataclass(slots=True)
class EvictRequest:
    node: str
    now_ns: int
    op: str = field(default="evict", init=False)


@dataclass(slots=True)
class CloseRequest:
    op: str = field(default="close", init=False)


Request = (
    DescribeRequest
    | OpenRequest
    | ChoicesRequest
    | ActRequest
    | CheckRequest
    | ReplyRequest
    | TurnRequest
    | SettleRequest
    | EvictRequest
    | CloseRequest
)


# ---------------------------------------------------------------------------
# Reply
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Reply:
    """Host reply envelope (v4)."""

    id: int
    ok: bool = True
    result: JsonValue | UnsetType = UNSET
    pending: bool = False
    error: ReplyError | None = None
    out: list[JsonValue] = field(default_factory=list)
    next_timer_ns: int | None = None
    timers: dict[str, int | None] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    done: list[DoneEntry] = field(default_factory=list)
    decisions: StreamDecisions = field(default_factory=StreamDecisions)
    nodes: list[NodeInfo] = field(default_factory=list)
    commands: list[Command] = field(default_factory=list)
    now_ns: int | None = None
    state: JsonValue | UnsetType = UNSET
    labels: list[Label] = field(default_factory=list)

    @classmethod
    def quiet(cls, id: int) -> Reply:
        return cls(id=id)

    @classmethod
    def with_result(cls, id: int, result: JsonValue) -> Reply:
        return cls(id=id, ok=True, result=result)

    @classmethod
    def as_pending(cls, id: int) -> Reply:
        return cls(id=id, ok=True, pending=True)

    @classmethod
    def failed(cls, id: int, error: ReplyError) -> Reply:
        return cls(id=id, ok=False, error=error)

    @property
    def failure(self) -> FailureWire | None:
        if self.error is None:
            return None
        return self.error.failure


# ---------------------------------------------------------------------------
# Internal validation & conversion helpers
# ---------------------------------------------------------------------------


def _encode_checked(value: Any, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    try:
        return encode_json(value, max_depth=max_depth)
    except JsonDepthError as exc:
        raise ProtocolError.frame_too_deep(exc.limit) from exc
    except JsonCodecError as exc:
        raise ProtocolError.malformed(str(exc)) from exc


def _validate_value_checked(
    value: Any, context: str | None = None, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> None:
    try:
        validate_json_value(value, max_depth=max_depth)
    except JsonDepthError as exc:
        raise ProtocolError.frame_too_deep(exc.limit) from exc
    except JsonCodecError as exc:
        if context:
            raise ProtocolError.malformed(f"{context}: {exc}") from exc
        raise ProtocolError.malformed(str(exc)) from exc


def _check_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError.malformed("missing or invalid id")
    if value > MAX_ID:
        raise ProtocolError.malformed(
            f"id {value} is past 2^53 - 1, which a JavaScript host can't read"
        )
    return int(value)


def _check_version(value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError.malformed(
            f"unsupported protocol version: {value!r} (expected {PROTOCOL_VERSION})"
        )
    if value != PROTOCOL_VERSION:
        raise ProtocolError.malformed(
            f"unsupported protocol version: {value} (expected {PROTOCOL_VERSION})"
        )


def _check_frame(line: bytes | str, limits: Limits) -> bytes:
    raw = line.encode("utf-8") if isinstance(line, str) else bytes(line)
    if len(raw) > limits.max_frame_bytes:
        raise ProtocolError.frame_too_large(len(raw), limits.max_frame_bytes)
    if json_depth(raw) > limits.max_depth:
        raise ProtocolError.frame_too_deep(limits.max_depth)
    trimmed = raw.strip(_ASCII_WHITESPACE)
    if not trimmed.startswith(b"{"):
        snippet = trimmed[:80].decode("utf-8", errors="replace")
        raise ProtocolError.stray_output(snippet)
    return trimmed


def _parse_object_line(
    line: bytes | str, *, max_depth: int, context: str
) -> dict[str, JsonValue]:
    try:
        parsed = parse_json(line, max_depth=max_depth)
    except JsonDepthError as exc:
        raise ProtocolError.frame_too_deep(exc.limit) from exc
    except JsonCodecError as exc:
        raise ProtocolError.malformed(f"{context}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProtocolError.malformed(f"{context}: frame must be a JSON object")
    return parsed


def _check_allowed_keys(obj: dict[str, Any], allowed: set[str], context: str) -> None:
    for key in obj:
        if key not in allowed:
            raise ProtocolError.malformed(f"{context}: unknown field '{key}'")


def _req_key(obj: dict[str, Any], key: str, context: str) -> Any:
    if key not in obj:
        raise ProtocolError.malformed(f"{context}: missing field '{key}'")
    return obj[key]


def _req_str(obj: dict[str, Any], key: str, context: str) -> str:
    val = _req_key(obj, key, context)
    if not isinstance(val, str):
        if val is None:
            raise ProtocolError.malformed(
                f"{context}: invalid type: null for field '{key}', expected string"
            )
        raise ProtocolError.malformed(f"{context}: '{key}' must be a string")
    return val


def _req_non_empty_str(obj: dict[str, Any], key: str, context: str) -> str:
    val = _req_str(obj, key, context)
    if not val:
        raise ProtocolError.malformed(f"{context}: '{key}' must not be empty")
    return val


def _req_bool(obj: dict[str, Any], key: str, context: str) -> bool:
    val = _req_key(obj, key, context)
    if not isinstance(val, bool):
        raise ProtocolError.malformed(f"{context}: '{key}' must be a boolean")
    return val


def _req_int(
    obj: dict[str, Any], key: str, context: str, min_val: int, max_val: int
) -> int:
    val = _req_key(obj, key, context)
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val or val > max_val:
        raise ProtocolError.malformed(
            f"{context}: '{key}' must be an integer in {min_val}..{max_val}"
        )
    return int(val)


def _check_int(value: Any, field_name: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val or value > max_val:
        raise ProtocolError.malformed(
            f"'{field_name}' must be an integer in {min_val}..{max_val}"
        )
    return int(value)


def _req_u64_str(obj: dict[str, Any], key: str, context: str) -> int:
    val = _req_key(obj, key, context)
    if not isinstance(val, str):
        raise ProtocolError.malformed(f"{context}: '{key}' must be a decimal u64 string")
    try:
        return parse_decimal_u64(val, f"{context}.{key}")
    except JsonCodecError as exc:
        raise ProtocolError.malformed(str(exc)) from exc


def _fmt_u64(value: int, field_name: str) -> str:
    try:
        return format_decimal_u64(value, field_name)
    except JsonCodecError as exc:
        raise ProtocolError.malformed(str(exc)) from exc


def _req_list(obj: dict[str, Any], key: str, context: str) -> list[Any]:
    val = _req_key(obj, key, context)
    if not isinstance(val, list):
        raise ProtocolError.malformed(f"{context}: '{key}' must be an array")
    return val


def _req_str_list(obj: dict[str, Any], key: str, context: str) -> list[str]:
    items = _req_list(obj, key, context)
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ProtocolError.malformed(f"{context}: '{key}' must be an array of strings")
        out.append(item)
    return out


def _req_dict(obj: dict[str, Any], key: str, context: str) -> dict[str, Any]:
    val = _req_key(obj, key, context)
    if not isinstance(val, dict):
        raise ProtocolError.malformed(f"{context}: '{key}' must be an object")
    return val


def _req_str_map(obj: dict[str, Any], key: str, context: str) -> dict[str, str]:
    mapping = _req_dict(obj, key, context)
    out: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(v, str):
            raise ProtocolError.malformed(f"{context}: '{key}.{k}' must be a string")
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# Headers & OpenCall
# ---------------------------------------------------------------------------


def _decode_headers(obj: dict[str, Any], context: str) -> dict[str, HeaderValue]:
    out: dict[str, HeaderValue] = {}
    for name, val in obj.items():
        if not name:
            raise ProtocolError.malformed(
                f"{context}: an open call's header name must not be empty"
            )
        if isinstance(val, str):
            out[name] = val
        elif isinstance(val, list):
            if len(val) < 2 or not all(isinstance(v, str) for v in val):
                raise ProtocolError.malformed(
                    f"{context}: header values are a string or an array of two or more strings"
                )
            out[name] = list(val)
        else:
            raise ProtocolError.malformed(
                f"{context}: header values are a string or an array of two or more strings"
            )
    return out


def _encode_headers(headers: dict[str, HeaderValue], context: str) -> dict[str, Any]:
    if not isinstance(headers, dict):
        raise ProtocolError.malformed(f"{context}: 'headers' must be an object")
    out: dict[str, Any] = {}
    for name, val in headers.items():
        if not isinstance(name, str) or not name:
            raise ProtocolError.malformed(
                f"{context}: an open call's header name must not be empty"
            )
        if isinstance(val, str):
            out[name] = val
        elif isinstance(val, list):
            if len(val) < 2 or not all(isinstance(v, str) for v in val):
                raise ProtocolError.malformed(
                    f"{context}: header values are a string or an array of two or more strings"
                )
            out[name] = list(val)
        else:
            raise ProtocolError.malformed(
                f"{context}: header values are a string or an array of two or more strings"
            )
    return out


def _decode_open_call(raw: Any, context: str) -> OpenCall:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{context}: open call must be an object")
    _check_allowed_keys(
        raw,
        {"id", "service", "method", "path", "headers", "body", "started"},
        context,
    )
    call_id = _req_non_empty_str(raw, "id", context)
    service = _req_non_empty_str(raw, "service", context)
    method = _req_non_empty_str(raw, "method", context)
    path = _req_non_empty_str(raw, "path", context)
    headers = _decode_headers(_req_dict(raw, "headers", context), context)
    body = _req_key(raw, "body", context)
    _validate_value_checked(body, f"{context}.body")
    started = _req_bool(raw, "started", context)
    return OpenCall(
        id=call_id,
        service=service,
        method=method,
        path=path,
        headers=headers,
        body=body,
        started=started,
    )


def _encode_open_call(call: OpenCall, context: str) -> dict[str, Any]:
    for field_name, val in (
        ("id", call.id),
        ("service", call.service),
        ("method", call.method),
        ("path", call.path),
    ):
        if not isinstance(val, str) or not val:
            raise ProtocolError.malformed(
                f"{context}: an open call's '{field_name}' must not be empty"
            )
    if not isinstance(call.started, bool):
        raise ProtocolError.malformed(f"{context}: 'started' must be a boolean")
    headers = _encode_headers(call.headers, context)
    _validate_value_checked(call.body, f"{context}.body")
    return {
        "id": call.id,
        "service": call.service,
        "method": call.method,
        "path": call.path,
        "headers": headers,
        "body": call.body,
        "started": call.started,
    }


def _decode_calls(raw: list[Any], context: str) -> list[OpenCall]:
    calls: list[OpenCall] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        call = _decode_open_call(item, f"{context}[{i}]")
        if call.id in seen:
            raise ProtocolError.malformed(
                f"{context}[{i}]: open call id {call.id!r} is given twice"
            )
        seen.add(call.id)
        calls.append(call)
    return calls


def _encode_calls(calls: Sequence[OpenCall], context: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, call in enumerate(calls):
        encoded = _encode_open_call(call, f"{context}[{i}]")
        if call.id in seen:
            raise ProtocolError.malformed(
                f"{context}[{i}]: open call id {call.id!r} is given twice"
            )
        seen.add(call.id)
        out.append(encoded)
    return out


# ---------------------------------------------------------------------------
# Schedules & Decisions codecs
# ---------------------------------------------------------------------------


def _decode_schedule(raw: Any, field_name: str) -> Schedule:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"'{field_name}' must be a schedule object")
    if "replay" in raw:
        _check_allowed_keys(raw, {"replay", "calls"}, field_name)
        replay_items = _req_list(raw, "replay", field_name)
        decisions: list[ReplayDecision] = []
        for idx, item in enumerate(replay_items):
            item_ctx = f"{field_name}.replay[{idx}]"
            if not isinstance(item, dict):
                raise ProtocolError.malformed(f"{item_ctx}: must be an object")
            _check_allowed_keys(item, {"at", "pick", "among", "nth"}, item_ctx)
            at = _req_int(item, "at", item_ctx, 0, MAX_U32)
            pick = _req_int(item, "pick", item_ctx, 0, MAX_U32)
            among = _req_str_list(item, "among", item_ctx) if "among" in item else None
            nth = _req_int(item, "nth", item_ctx, 1, MAX_U32) if "nth" in item else None
            decisions.append(ReplayDecision(at=at, pick=pick, among=among, nth=nth))
        calls = _req_int(raw, "calls", field_name, 1, MAX_U32) if "calls" in raw else None
        return ReplaySchedule(replay=decisions, calls=calls)

    _check_allowed_keys(raw, {"strategy", "seed", "depth", "points", "calls"}, field_name)
    strategy_str = _req_str(raw, "strategy", field_name)
    try:
        strategy = ScheduleKind(strategy_str)
    except ValueError as exc:
        raise ProtocolError.malformed(
            f"'{field_name}.strategy' must be 'random' or 'pct', got {strategy_str!r}"
        ) from exc
    seed = _req_u64_str(raw, "seed", field_name)
    depth: int | None = None
    if "depth" in raw:
        depth_val = raw["depth"]
        if isinstance(depth_val, bool) or not isinstance(depth_val, int):
            raise ProtocolError.malformed(f"'{field_name}.depth' must be an integer")
        if depth_val < 1:
            raise ProtocolError.malformed(f"'{field_name}.depth' must be at least 1")
        if depth_val > MAX_PCT_DEPTH:
            raise ProtocolError.malformed(
                f"'{field_name}.depth' must be at most {MAX_PCT_DEPTH}"
            )
        depth = depth_val
    points = _req_int(raw, "points", field_name, 1, MAX_U32) if "points" in raw else None
    calls = _req_int(raw, "calls", field_name, 1, MAX_U32) if "calls" in raw else None
    return StrategySchedule(
        strategy=strategy, seed=seed, depth=depth, points=points, calls=calls
    )


def _encode_schedule(schedule: Schedule, field_name: str) -> dict[str, Any]:
    if isinstance(schedule, ReplaySchedule):
        replay_out: list[dict[str, Any]] = []
        for idx, dec in enumerate(schedule.replay):
            item_ctx = f"{field_name}.replay[{idx}]"
            entry: dict[str, Any] = {
                "at": _check_int(dec.at, f"{item_ctx}.at", 0, MAX_U32),
                "pick": _check_int(dec.pick, f"{item_ctx}.pick", 0, MAX_U32),
            }
            if dec.among is not None:
                if not isinstance(dec.among, list) or not all(
                    isinstance(x, str) for x in dec.among
                ):
                    raise ProtocolError.malformed(
                        f"'{item_ctx}.among' must be a list of strings"
                    )
                entry["among"] = list(dec.among)
            if dec.nth is not None:
                entry["nth"] = _check_int(dec.nth, f"{field_name}.replay.nth", 1, MAX_U32)
            replay_out.append(entry)
        out: dict[str, Any] = {"replay": replay_out}
        if schedule.calls is not None:
            out["calls"] = _check_int(schedule.calls, f"{field_name}.calls", 1, MAX_U32)
        return out

    if isinstance(schedule, StrategySchedule):
        if not isinstance(schedule.strategy, ScheduleKind):
            raise ProtocolError.malformed(
                f"'{field_name}.strategy' must be a ScheduleKind"
            )
        out = {
            "strategy": schedule.strategy.value,
            "seed": _fmt_u64(schedule.seed, f"{field_name}.seed"),
        }
        if schedule.depth is not None:
            if isinstance(schedule.depth, bool) or not isinstance(schedule.depth, int):
                raise ProtocolError.malformed(f"'{field_name}.depth' must be an integer")
            if schedule.depth < 1:
                raise ProtocolError.malformed(f"'{field_name}.depth' must be at least 1")
            if schedule.depth > MAX_PCT_DEPTH:
                raise ProtocolError.malformed(
                    f"'{field_name}.depth' must be at most {MAX_PCT_DEPTH}"
                )
            out["depth"] = schedule.depth
        if schedule.points is not None:
            out["points"] = _check_int(schedule.points, f"{field_name}.points", 1, MAX_U32)
        if schedule.calls is not None:
            out["calls"] = _check_int(schedule.calls, f"{field_name}.calls", 1, MAX_U32)
        return out

    raise ProtocolError.malformed(f"'{field_name}' must be a Schedule")


def _decode_step_schedules(raw: Any) -> StepSchedules:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed("'schedules' must be an object")
    _check_allowed_keys(raw, {"platform", "runtime", "db"}, "schedules")
    platform = (
        _decode_schedule(raw["platform"], "schedules.platform")
        if "platform" in raw
        else None
    )
    runtime = (
        _decode_schedule(raw["runtime"], "schedules.runtime")
        if "runtime" in raw
        else None
    )
    db = _decode_schedule(raw["db"], "schedules.db") if "db" in raw else None
    return StepSchedules(platform=platform, runtime=runtime, db=db)


def _encode_step_schedules(schedules: StepSchedules) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if schedules.platform is not None:
        out["platform"] = _encode_schedule(schedules.platform, "schedules.platform")
    if schedules.runtime is not None:
        out["runtime"] = _encode_schedule(schedules.runtime, "schedules.runtime")
    if schedules.db is not None:
        out["db"] = _encode_schedule(schedules.db, "schedules.db")
    return out


def _decode_schedule_log(raw: Any, stream: str) -> ScheduleLog:
    ctx = f"decisions.{stream}"
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{ctx}: must be an object")
    _check_allowed_keys(raw, {"decisions", "labels", "forced"}, ctx)
    raw_decisions = _req_list(raw, "decisions", ctx)
    decisions: list[ScheduleDecision] = []
    for idx, item in enumerate(raw_decisions):
        item_ctx = f"{ctx}.decisions[{idx}]"
        if not isinstance(item, dict):
            raise ProtocolError.malformed(f"{item_ctx}: must be an object")
        _check_allowed_keys(item, {"pick", "runnable"}, item_ctx)
        pick = _req_int(item, "pick", item_ctx, 0, MAX_U32)
        runnable = _req_str_list(item, "runnable", item_ctx)
        if pick >= len(runnable):
            raise ProtocolError.malformed(
                f"reply: a {stream} decision's pick {pick} is outside its {len(runnable)} candidates"
            )
        decisions.append(ScheduleDecision(pick=pick, runnable=runnable))
    labels = _req_str_map(raw, "labels", ctx) if "labels" in raw else {}
    forced = _req_int(raw, "forced", ctx, 0, U64_MAX)
    return ScheduleLog(decisions=decisions, labels=labels, forced=forced)


def _encode_schedule_log(log: ScheduleLog, stream: str) -> dict[str, Any]:
    decisions_out: list[dict[str, Any]] = []
    for idx, dec in enumerate(log.decisions):
        pick = _check_int(dec.pick, f"decisions.{stream}.decisions[{idx}].pick", 0, MAX_U32)
        if not isinstance(dec.runnable, list) or not all(
            isinstance(x, str) for x in dec.runnable
        ):
            raise ProtocolError.malformed(
                f"decisions.{stream}.decisions[{idx}].runnable must be a list of strings"
            )
        if pick >= len(dec.runnable):
            raise ProtocolError.malformed(
                f"reply: a {stream} decision's pick {pick} is outside its {len(dec.runnable)} candidates"
            )
        decisions_out.append({"pick": pick, "runnable": list(dec.runnable)})

    out: dict[str, Any] = {"decisions": decisions_out}
    if log.labels:
        sorted_labels: dict[str, str] = {}
        for k, v in sorted(log.labels.items(), key=lambda kv: kv[0].encode("utf-8")):
            if not isinstance(k, str) or not isinstance(v, str):
                raise ProtocolError.malformed(
                    f"decisions.{stream}.labels must map strings to strings"
                )
            sorted_labels[k] = v
        out["labels"] = sorted_labels
    out["forced"] = _check_int(log.forced, f"decisions.{stream}.forced", 0, U64_MAX)
    return out


def _decode_stream_decisions(raw: Any) -> StreamDecisions:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed("reply: 'decisions' must be an object")
    _check_allowed_keys(raw, {"platform", "runtime", "db"}, "decisions")
    platform = _decode_schedule_log(_req_key(raw, "platform", "decisions"), "platform")
    runtime = _decode_schedule_log(_req_key(raw, "runtime", "decisions"), "runtime")
    db = _decode_schedule_log(raw["db"], "db") if "db" in raw else ScheduleLog()
    return StreamDecisions(platform=platform, runtime=runtime, db=db)


def _encode_stream_decisions(decisions: StreamDecisions) -> dict[str, Any]:
    out: dict[str, Any] = {
        "platform": _encode_schedule_log(decisions.platform, "platform"),
        "runtime": _encode_schedule_log(decisions.runtime, "runtime"),
    }
    if not decisions.db.is_empty():
        out["db"] = _encode_schedule_log(decisions.db, "db")
    return out


# ---------------------------------------------------------------------------
# Commands, Failures, Errors, Events, DoneEntry, NodeInfo
# ---------------------------------------------------------------------------


def _decode_command(raw: Any, at: str) -> Command:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{at}: command must be an object")
    keys = list(raw.keys())
    if len(keys) != 1:
        raise ProtocolError.malformed(
            f"{at}: a command is exactly one of 'send', 'serviceReply' or 'env'"
        )
    key = keys[0]
    if key == "send":
        send = _req_dict(raw, "send", at)
        _check_allowed_keys(send, {"host", "action", "id"}, f"{at}.send")
        host = _req_non_empty_str(send, "host", f"{at}.send")
        action = _req_key(send, "action", f"{at}.send")
        _validate_value_checked(action, f"{at}.action")
        send_id = _req_non_empty_str(send, "id", f"{at}.send")
        return SendCommand(host=host, action=action, id=send_id)
    if key == "serviceReply":
        sr = _req_dict(raw, "serviceReply", at)
        _check_allowed_keys(sr, {"service", "call", "part"}, f"{at}.serviceReply")
        service = _req_non_empty_str(sr, "service", f"{at}.serviceReply")
        call = _req_non_empty_str(sr, "call", f"{at}.serviceReply")
        part = _req_key(sr, "part", f"{at}.serviceReply")
        _validate_value_checked(part, f"{at}.part")
        return ServiceReplyCommand(service=service, call=call, part=part)
    if key == "env":
        env_val = raw["env"]
        if not isinstance(env_val, dict):
            raise ProtocolError.malformed(
                f"{at}.env: an env command needs a non-empty 'kind'"
            )
        _validate_value_checked(env_val, f"{at}.env")
        kind = env_val.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ProtocolError.malformed(
                f"{at}.env: an env command needs a non-empty 'kind'"
            )
        return EnvCommand(action=env_val)
    raise ProtocolError.malformed(
        f"{at}: unknown command '{key}'"
    )


def _encode_command(command: Command, at: str) -> dict[str, Any]:
    if isinstance(command, SendCommand):
        if not isinstance(command.host, str) or not command.host:
            raise ProtocolError.malformed(f"{at}: 'host' must not be empty")
        if not isinstance(command.id, str) or not command.id:
            raise ProtocolError.malformed(f"{at}: 'id' must not be empty")
        _validate_value_checked(command.action, f"{at}.action")
        return {
            "send": {
                "host": command.host,
                "action": command.action,
                "id": command.id,
            }
        }
    if isinstance(command, ServiceReplyCommand):
        if not isinstance(command.service, str) or not command.service:
            raise ProtocolError.malformed(f"{at}: 'service' must not be empty")
        if not isinstance(command.call, str) or not command.call:
            raise ProtocolError.malformed(f"{at}: 'call' must not be empty")
        _validate_value_checked(command.part, f"{at}.part")
        return {
            "serviceReply": {
                "service": command.service,
                "call": command.call,
                "part": command.part,
            }
        }
    if isinstance(command, EnvCommand):
        if not isinstance(command.action, dict):
            raise ProtocolError.malformed(
                f"{at}.env: an env command needs a non-empty 'kind'"
            )
        _validate_value_checked(command.action, f"{at}.env")
        kind = command.action.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ProtocolError.malformed(
                f"{at}.env: an env command needs a non-empty 'kind'"
            )
        return {"env": command.action}
    raise ProtocolError.malformed(
        f"{at}: a command is exactly one of 'send', 'serviceReply' or 'env'"
    )


def _decode_commands(raw: list[Any]) -> list[Command]:
    out: list[Command] = []
    send_ids: set[str] = set()
    for i, item in enumerate(raw):
        at = f"commands[{i}]"
        cmd = _decode_command(item, at)
        if isinstance(cmd, SendCommand):
            if cmd.id in send_ids:
                raise ProtocolError.malformed(
                    f'{at}: send id "{cmd.id}" is given twice'
                )
            send_ids.add(cmd.id)
        out.append(cmd)
    return out


def _encode_commands(commands: Sequence[Command]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    send_ids: set[str] = set()
    for i, cmd in enumerate(commands):
        at = f"commands[{i}]"
        encoded = _encode_command(cmd, at)
        if isinstance(cmd, SendCommand):
            if cmd.id in send_ids:
                raise ProtocolError.malformed(
                    f'{at}: send id "{cmd.id}" is given twice'
                )
            send_ids.add(cmd.id)
        out.append(encoded)
    return out


def _decode_failure(raw: Any, at: str) -> FailureWire:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{at}: failure must be an object")
    _check_allowed_keys(
        raw,
        {"name", "message", "expected", "observed", "pattern", "knownBug", "issue"},
        at,
    )
    name = _req_non_empty_str(raw, "name", at) if "name" in raw else None
    message = _req_str(raw, "message", at)
    expected: JsonValue | UnsetType = UNSET
    if "expected" in raw:
        expected = raw["expected"]
        _validate_value_checked(expected, f"{at}: failure expected")
    observed: JsonValue | UnsetType = UNSET
    if "observed" in raw:
        observed = raw["observed"]
        _validate_value_checked(observed, f"{at}: failure observed")
    pattern: JsonValue | UnsetType = UNSET
    if "pattern" in raw:
        pattern = raw["pattern"]
        _validate_value_checked(pattern, f"{at}: failure pattern")
    known_bug = False
    if "knownBug" in raw:
        if raw["knownBug"] is not True:
            raise ProtocolError.malformed(f"{at}: 'knownBug' is true when present")
        known_bug = True
    issue = _req_non_empty_str(raw, "issue", at) if "issue" in raw else None
    return FailureWire(
        name=name,
        message=message,
        expected=expected,
        observed=observed,
        pattern=pattern,
        known_bug=known_bug,
        issue=issue,
    )


def _encode_failure(failure: FailureWire, at: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if failure.name is not None:
        if not isinstance(failure.name, str) or not failure.name:
            raise ProtocolError.malformed(f"{at}: a failure's 'name' must not be empty")
        out["name"] = failure.name
    if not isinstance(failure.message, str):
        raise ProtocolError.malformed(f"{at}: a failure's 'message' must be a string")
    out["message"] = failure.message
    if failure.expected is not UNSET:
        _validate_value_checked(failure.expected, f"{at}: failure expected")
        out["expected"] = failure.expected
    if failure.observed is not UNSET:
        _validate_value_checked(failure.observed, f"{at}: failure observed")
        out["observed"] = failure.observed
    if failure.pattern is not UNSET:
        _validate_value_checked(failure.pattern, f"{at}: failure pattern")
        out["pattern"] = failure.pattern
    if failure.known_bug:
        out["knownBug"] = True
    if failure.issue is not None:
        if not isinstance(failure.issue, str) or not failure.issue:
            raise ProtocolError.malformed(f"{at}: a failure's 'issue' must not be empty")
        out["issue"] = failure.issue
    return out


def _decode_reply_error(raw: Any) -> ReplyError:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed("reply: 'error' must be an object")
    _check_allowed_keys(raw, {"kind", "message", "stack", "phase", "failure"}, "reply error")
    kind_str = _req_str(raw, "kind", "reply error")
    try:
        kind = ErrorKind(kind_str)
    except ValueError as exc:
        raise ProtocolError.malformed(
            f"reply error: unknown error kind {kind_str!r}"
        ) from exc
    message = _req_str(raw, "message", "reply error")
    stack = _req_str(raw, "stack", "reply error") if "stack" in raw else None
    phase = _req_non_empty_str(raw, "phase", "reply error") if "phase" in raw else None
    failure = (
        _decode_failure(raw["failure"], "reply error") if "failure" in raw else None
    )
    if kind is ErrorKind.ASSERT and failure is None:
        raise ProtocolError.malformed("reply: an 'assert' error needs its 'failure'")
    if kind is not ErrorKind.ASSERT and failure is not None:
        raise ProtocolError.malformed("reply: 'failure' comes only with an 'assert' error")
    return ReplyError(kind=kind, message=message, stack=stack, phase=phase, failure=failure)


def _encode_reply_error(error: ReplyError) -> dict[str, Any]:
    if not isinstance(error.kind, ErrorKind):
        raise ProtocolError.malformed("reply error: 'kind' must be an ErrorKind")
    if not isinstance(error.message, str):
        raise ProtocolError.malformed("reply error: 'message' must be a string")
    if error.kind is ErrorKind.ASSERT and error.failure is None:
        raise ProtocolError.malformed("reply: an 'assert' error needs its 'failure'")
    if error.kind is not ErrorKind.ASSERT and error.failure is not None:
        raise ProtocolError.malformed("reply: 'failure' comes only with an 'assert' error")
    out: dict[str, Any] = {
        "kind": error.kind.value,
        "message": error.message,
    }
    if error.stack is not None:
        if not isinstance(error.stack, str):
            raise ProtocolError.malformed("reply error: 'stack' must be a string")
        out["stack"] = error.stack
    if error.phase is not None:
        if not isinstance(error.phase, str) or not error.phase:
            raise ProtocolError.malformed("reply error: 'phase' must not be empty")
        out["phase"] = error.phase
    if error.failure is not None:
        out["failure"] = _encode_failure(error.failure, "reply error")
    return out


def _decode_event(raw: Any, context: str) -> Event:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{context}: event must be an object")
    _check_allowed_keys(raw, {"node", "name", "tNs", "data"}, context)
    node = _req_str(raw, "node", context)
    name = _req_str(raw, "name", context)
    t_ns = _req_u64_str(raw, "tNs", context)
    data: JsonValue | UnsetType = UNSET
    if "data" in raw:
        data = raw["data"]
        _validate_value_checked(data, f"{context}.data")
    return Event(node=node, name=name, t_ns=t_ns, data=data)


def _encode_event(ev: Event, context: str) -> dict[str, Any]:
    if not isinstance(ev.node, str):
        raise ProtocolError.malformed(f"{context}: 'node' must be a string")
    if not isinstance(ev.name, str):
        raise ProtocolError.malformed(f"{context}: 'name' must be a string")
    out: dict[str, Any] = {
        "node": ev.node,
        "name": ev.name,
        "tNs": _fmt_u64(ev.t_ns, f"{context}.tNs"),
    }
    if ev.data is not UNSET:
        _validate_value_checked(ev.data, f"{context}.data")
        out["data"] = ev.data
    return out


def _decode_done_entry(raw: Any, context: str) -> DoneEntry:
    if not isinstance(raw, dict):
        raise ProtocolError.malformed(f"{context}: done entry must be an object")
    _check_allowed_keys(raw, {"id", "result", "error", "stack"}, context)
    entry_id = _req_int(raw, "id", context, 0, U64_MAX)
    has_result = "result" in raw
    has_error = "error" in raw
    has_stack = "stack" in raw
    if has_result and has_error:
        raise ProtocolError.malformed(
            "a done entry has exactly one of 'result' or 'error'"
        )
    if not has_result and not has_error:
        raise ProtocolError.malformed(
            "a done entry has exactly one of 'result' or 'error'"
        )
    if has_result:
        if has_stack:
            raise ProtocolError.malformed(
                "a done entry's 'stack' comes only with its 'error'"
            )
        result = raw["result"]
        _validate_value_checked(result, f"{context}.result")
        return DoneEntry(id=entry_id, result=result)
    error_str = _req_str(raw, "error", context)
    stack_str = _req_str(raw, "stack", context) if has_stack else None
    return DoneEntry(id=entry_id, error=error_str, stack=stack_str)


def _encode_done_entry(entry: DoneEntry, context: str) -> dict[str, Any]:
    entry_id = _check_int(entry.id, f"{context}.id", 0, U64_MAX)
    has_result = entry.result is not UNSET
    has_error = entry.error is not None
    if has_result == has_error:
        raise ProtocolError.malformed(
            "a done entry has exactly one of 'result' or 'error'"
        )
    if has_result:
        if entry.stack is not None:
            raise ProtocolError.malformed(
                "a done entry's 'stack' comes only with its 'error'"
            )
        _validate_value_checked(entry.result, f"{context}.result")
        return {"id": entry_id, "result": entry.result}
    if not isinstance(entry.error, str):
        raise ProtocolError.malformed(f"{context}: 'error' must be a string")
    out: dict[str, Any] = {"id": entry_id, "error": entry.error}
    if entry.stack is not None:
        if not isinstance(entry.stack, str):
            raise ProtocolError.malformed(f"{context}: 'stack' must be a string")
        out["stack"] = entry.stack
    return out


# ---------------------------------------------------------------------------
# DescribeResult & ChoicesResult codecs
# ---------------------------------------------------------------------------


def _encode_cover(cover: Sequence[CoverRequirement]) -> list[dict[str, Any]]:
    check_cover(cover)
    return [{"label": req.label, "minPercent": float(req.min_percent)} for req in cover]


def _decode_cover(raw: Any) -> list[CoverRequirement]:
    if not isinstance(raw, list):
        raise ProtocolError.malformed("describe result: 'cover' must be an array")
    out: list[CoverRequirement] = []
    for idx, item in enumerate(raw):
        ctx = f"describe result: cover[{idx}]"
        if not isinstance(item, dict):
            raise ProtocolError.malformed(f"{ctx}: must be an object")
        _check_allowed_keys(item, {"label", "minPercent"}, ctx)
        label = _req_str(item, "label", ctx)
        min_pct = _req_key(item, "minPercent", ctx)
        if isinstance(min_pct, bool) or not isinstance(min_pct, (int, float)):
            raise ProtocolError.malformed(
                "describe result: a cover 'minPercent' must be a finite number from 0 to 100"
            )
        req = CoverRequirement(label=label, min_percent=float(min_pct))
        req.validate()
        out.append(req)
    check_cover(out)
    return out


def encode_test_info(info: TestInfo) -> dict[str, Any]:
    """Encode a single TestInfo to its wire dict in exact field order."""
    if not isinstance(info.id, str) or not info.id:
        raise ProtocolError.malformed("describe result: a test's 'id' must not be empty")
    out: dict[str, Any] = {"id": info.id}
    if info.description is not None:
        if not isinstance(info.description, str):
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} 'description' must be a string"
            )
        out["description"] = info.description
    if info.max_steps is not None:
        if isinstance(info.max_steps, bool) or not isinstance(info.max_steps, int) or info.max_steps < 1 or info.max_steps > MAX_U32:
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} has invalid 'maxSteps'"
            )
        out["maxSteps"] = info.max_steps
    if info.bug is not None:
        if not isinstance(info.bug, str) or not info.bug:
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} has an empty 'bug'"
            )
        out["bug"] = info.bug
    if info.services is not None:
        if not isinstance(info.services, list) or any(
            not isinstance(s, str) or not s for s in info.services
        ):
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} names an empty service"
            )
        out["services"] = list(info.services)
    if not isinstance(info.hosts, list) or not info.hosts:
        raise ProtocolError.malformed(
            f"describe result: test {info.id!r} names no hosts"
        )
    seen_hosts: set[str] = set()
    for host in info.hosts:
        if not isinstance(host, str) or not host:
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} names an empty host"
            )
        if host in seen_hosts:
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} names host {host!r} twice"
            )
        seen_hosts.add(host)
    out["hosts"] = list(info.hosts)
    if info.concurrency is not None:
        if (
            isinstance(info.concurrency, bool)
            or not isinstance(info.concurrency, int)
            or info.concurrency < 2
            or info.concurrency > MAX_U32
        ):
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} has 'concurrency' below 2"
            )
        out["concurrency"] = info.concurrency
    if info.allow_pending is not None:
        if not isinstance(info.allow_pending, bool):
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} 'allowPending' must be a boolean"
            )
        out["allowPending"] = info.allow_pending
    if info.processes is not None:
        if (
            isinstance(info.processes, bool)
            or not isinstance(info.processes, int)
            or info.processes < 1
            or info.processes > MAX_U32
        ):
            raise ProtocolError.malformed(
                f"describe result: test {info.id!r} has 'processes' 0"
            )
        out["processes"] = info.processes
    if info.cover is not None and len(info.cover) > 0:
        out["cover"] = _encode_cover(info.cover)
    return out


def encode_describe_result(result: DescribeResult) -> dict[str, Any]:
    """Validate and encode a DescribeResult into its JSON-serializable dict."""
    seen: set[str] = set()
    tests_out: list[dict[str, Any]] = []
    for info in result.tests:
        encoded = encode_test_info(info)
        if info.id in seen:
            raise ProtocolError.malformed(
                f"describe result: test id {info.id!r} is given twice"
            )
        seen.add(info.id)
        tests_out.append(encoded)
    return {"tests": tests_out}


def decode_describe_result(raw: str | bytes | JsonValue) -> DescribeResult:
    """Strictly decode a describe reply's result payload."""
    if isinstance(raw, (str, bytes)):
        try:
            obj = parse_json(raw, max_depth=DEFAULT_MAX_DEPTH)
        except JsonDepthError as exc:
            raise ProtocolError.frame_too_deep(exc.limit) from exc
        except JsonCodecError as exc:
            raise ProtocolError.malformed(f"invalid describe result: {exc}") from exc
    else:
        _validate_value_checked(raw, "invalid describe result")
        obj = raw

    if not isinstance(obj, dict):
        raise ProtocolError.malformed("invalid describe result: expected object")
    _check_allowed_keys(obj, {"tests"}, "describe result")
    raw_tests = _req_list(obj, "tests", "describe result")
    tests: list[TestInfo] = []
    seen_ids: set[str] = set()
    allowed_fields = {
        "id",
        "description",
        "maxSteps",
        "bug",
        "services",
        "hosts",
        "concurrency",
        "allowPending",
        "processes",
        "cover",
    }
    for idx, item in enumerate(raw_tests):
        ctx = f"describe result: tests[{idx}]"
        if not isinstance(item, dict):
            raise ProtocolError.malformed(f"{ctx}: must be an object")
        _check_allowed_keys(item, allowed_fields, ctx)
        test_id = _req_non_empty_str(item, "id", ctx)
        if test_id in seen_ids:
            raise ProtocolError.malformed(
                f"describe result: test id {test_id!r} is given twice"
            )
        seen_ids.add(test_id)
        description = _req_str(item, "description", ctx) if "description" in item else None
        max_steps = _req_int(item, "maxSteps", ctx, 1, MAX_U32) if "maxSteps" in item else None
        bug = _req_non_empty_str(item, "bug", ctx) if "bug" in item else None
        services: list[str] | None = None
        if "services" in item:
            services = _req_str_list(item, "services", ctx)
            if any(not s for s in services):
                raise ProtocolError.malformed(
                    f"describe result: test {test_id!r} names an empty service"
                )
        hosts = _req_str_list(item, "hosts", ctx)
        if not hosts:
            raise ProtocolError.malformed(
                f"describe result: test {test_id!r} names no hosts"
            )
        seen_hosts: set[str] = set()
        for host in hosts:
            if not host:
                raise ProtocolError.malformed(
                    f"describe result: test {test_id!r} names an empty host"
                )
            if host in seen_hosts:
                raise ProtocolError.malformed(
                    f"describe result: test {test_id!r} names host {host!r} twice"
                )
            seen_hosts.add(host)
        concurrency = (
            _req_int(item, "concurrency", ctx, 2, MAX_U32)
            if "concurrency" in item
            else None
        )
        allow_pending = (
            _req_bool(item, "allowPending", ctx) if "allowPending" in item else None
        )
        processes = (
            _req_int(item, "processes", ctx, 1, MAX_U32)
            if "processes" in item
            else None
        )
        cover = _decode_cover(item["cover"]) if "cover" in item else None
        tests.append(
            TestInfo(
                id=test_id,
                description=description,
                max_steps=max_steps,
                bug=bug,
                services=services,
                hosts=hosts,
                concurrency=concurrency,
                allow_pending=allow_pending,
                processes=processes,
                cover=cover,
            )
        )
    return DescribeResult(tests=tests)


def encode_choice(choice: ChoiceWire) -> dict[str, Any]:
    """Encode one ChoiceWire in exact wire field order."""
    out: dict[str, Any] = {}
    if choice.weight is not None:
        if (
            isinstance(choice.weight, bool)
            or not isinstance(choice.weight, int)
            or choice.weight < 1
            or choice.weight > MAX_U32
        ):
            raise ProtocolError.malformed("a choice's 'weight' must be at least 1")
        out["weight"] = choice.weight
    if isinstance(choice, ExactChoiceWire):
        _validate_value_checked(choice.action, "choice.action")
        out["action"] = choice.action
        return out
    if isinstance(choice, GeneratedChoiceWire):
        if not isinstance(choice.name, str) or not choice.name:
            raise ProtocolError.malformed(
                "a generated choice's 'name' must not be empty"
            )
        if not isinstance(choice.gen, dict):
            raise ProtocolError.malformed("a generated choice's 'gen' must be an object")
        _validate_value_checked(choice.gen, "choice.gen")
        out["name"] = choice.name
        out["gen"] = choice.gen
        return out
    raise ProtocolError.malformed("choice must be ExactChoiceWire or GeneratedChoiceWire")


def encode_choices_result(result: ChoicesResult) -> dict[str, Any]:
    """Validate and encode a ChoicesResult into its JSON-serializable dict."""
    return {"choices": [encode_choice(choice) for choice in result.choices]}


def decode_choices_result(raw: str | bytes | JsonValue) -> ChoicesResult:
    """Strictly decode a choices reply's result payload."""
    if isinstance(raw, (str, bytes)):
        try:
            obj = parse_json(raw, max_depth=DEFAULT_MAX_DEPTH)
        except JsonDepthError as exc:
            raise ProtocolError.frame_too_deep(exc.limit) from exc
        except JsonCodecError as exc:
            raise ProtocolError.malformed(f"invalid choices result: {exc}") from exc
    else:
        _validate_value_checked(raw, "invalid choices result")
        obj = raw

    if not isinstance(obj, dict):
        raise ProtocolError.malformed("invalid choices result: expected object")
    _check_allowed_keys(obj, {"choices"}, "choices result")
    raw_choices = _req_list(obj, "choices", "choices result")
    choices: list[ChoiceWire] = []
    for idx, item in enumerate(raw_choices):
        ctx = f"choices result: choice {idx}"
        if not isinstance(item, dict):
            raise ProtocolError.malformed(f"{ctx}: must be an object")
        _check_allowed_keys(item, {"weight", "action", "name", "gen"}, ctx)
        weight: int | None = None
        if "weight" in item:
            w = item["weight"]
            if isinstance(w, bool) or not isinstance(w, int) or w < 1 or w > MAX_U32:
                raise ProtocolError.malformed("a choice's 'weight' must be at least 1")
            weight = w
        has_action = "action" in item
        has_name = "name" in item
        has_gen = "gen" in item
        if has_action and (has_name or has_gen):
            raise ProtocolError.malformed(
                "a generated choice has 'name' and 'gen', not 'action'"
            )
        if has_action:
            action = item["action"]
            _validate_value_checked(action, f"{ctx}.action")
            choices.append(ExactChoiceWire(action=action, weight=weight))
        elif has_name and has_gen:
            name = _req_non_empty_str(item, "name", ctx)
            gen = item["gen"]
            if not isinstance(gen, dict):
                raise ProtocolError.malformed(
                    f"choices result: choice {idx}'s 'gen' must be an object"
                )
            _validate_value_checked(gen, f"{ctx}.gen")
            choices.append(GeneratedChoiceWire(name=name, gen=gen, weight=weight))
        elif has_name:
            raise ProtocolError.malformed(
                "a generated choice needs a 'gen' beside its 'name'"
            )
        elif has_gen:
            raise ProtocolError.malformed(
                "a generated choice needs a 'name' beside its 'gen'"
            )
        else:
            raise ProtocolError.malformed(
                "a choice has an 'action' or a 'name' and 'gen'"
            )
    return ChoicesResult(choices=choices)


# ---------------------------------------------------------------------------
# Request encode / decode
# ---------------------------------------------------------------------------


def encode_request(request_id: int, req: Request) -> bytes:
    """Encode a host request as one JSON line (ending with '\\n') in exact wire field order."""
    _check_id(request_id)
    out: dict[str, Any] = {"v": PROTOCOL_VERSION, "id": request_id, "op": req.op}

    if isinstance(req, DescribeRequest):
        pass
    elif isinstance(req, OpenRequest):
        out["seed"] = _fmt_u64(req.seed, "open.seed")
        out["nowNs"] = _fmt_u64(req.now_ns, "open.nowNs")
        if not isinstance(req.nodes, list) or not all(isinstance(n, str) for n in req.nodes):
            raise ProtocolError.malformed("open request: 'nodes' must be a list of strings")
        if len(set(req.nodes)) != len(req.nodes):
            raise ProtocolError.malformed("open request: 'nodes' has duplicates")
        out["nodes"] = list(req.nodes)
        if not isinstance(req.urls, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in req.urls.items()
        ):
            raise ProtocolError.malformed("open request: 'urls' must map strings to strings")
        out["urls"] = dict(req.urls)
        if not isinstance(req.data_dir, str):
            raise ProtocolError.malformed("open request: 'dataDir' must be a string")
        out["dataDir"] = req.data_dir
        if req.shared_dir is not None:
            if not isinstance(req.shared_dir, str):
                raise ProtocolError.malformed("open request: 'sharedDir' must be a string")
            out["sharedDir"] = req.shared_dir
        if req.record_dir is not None:
            if not isinstance(req.record_dir, str):
                raise ProtocolError.malformed("open request: 'recordDir' must be a string")
            out["recordDir"] = req.record_dir
        if req.test is not None:
            if not isinstance(req.test, str) or not req.test:
                raise ProtocolError.malformed("open request: 'test' must not be empty")
            out["test"] = req.test
        if req.bug is not None:
            if not isinstance(req.bug, str) or not req.bug:
                raise ProtocolError.malformed("open request: 'bug' must not be empty")
        out["bug"] = req.bug
        if not isinstance(req.restart, bool):
            raise ProtocolError.malformed("open request: 'restart' must be a boolean")
        out["restart"] = req.restart
    elif isinstance(req, ActRequest):
        if not isinstance(req.node, str) or not req.node:
            raise ProtocolError.malformed("act request: 'node' must not be empty")
        _validate_value_checked(req.action, "act.action")
        out["node"] = req.node
        out["nowNs"] = _fmt_u64(req.now_ns, "act.nowNs")
        out["action"] = req.action
        out["schedules"] = _encode_step_schedules(req.schedules)
    elif isinstance(req, TurnRequest):
        if not isinstance(req.node, str) or not req.node:
            raise ProtocolError.malformed("turn request: 'node' must not be empty")
        has_deliver = req.deliver is not UNSET
        has_timers = req.timers is True
        if has_deliver == has_timers:
            raise ProtocolError.malformed(
                "turn request: a turn has exactly one of 'deliver' or 'timers'"
            )
        out["node"] = req.node
        out["nowNs"] = _fmt_u64(req.now_ns, "turn.nowNs")
        if has_deliver:
            if not isinstance(req.deliver, dict):
                raise ProtocolError.malformed("turn request: 'deliver' must be an object")
            _validate_value_checked(req.deliver, "turn.deliver")
            out["deliver"] = req.deliver
        else:
            out["timers"] = True
        out["schedules"] = _encode_step_schedules(req.schedules)
    elif isinstance(req, (SettleRequest, EvictRequest)):
        if not isinstance(req.node, str) or not req.node:
            raise ProtocolError.malformed(f"{req.op} request: 'node' must not be empty")
        out["node"] = req.node
        out["nowNs"] = _fmt_u64(req.now_ns, f"{req.op}.nowNs")
    elif isinstance(req, (ChoicesRequest, CheckRequest)):
        out["nowNs"] = _fmt_u64(req.now_ns, f"{req.op}.nowNs")
        out["calls"] = _encode_calls(req.calls, "calls")
    elif isinstance(req, ReplyRequest):
        if not isinstance(req.node, str) or not req.node:
            raise ProtocolError.malformed("reply request: 'node' must not be empty")
        out["node"] = req.node
        out["nowNs"] = _fmt_u64(req.now_ns, "reply.nowNs")
        out["calls"] = _encode_calls(req.calls, "calls")
    elif isinstance(req, CloseRequest):
        pass
    else:
        raise ProtocolError.malformed(f"unsupported request type: {type(req).__name__}")

    return (_encode_checked(out) + "\n").encode("utf-8")


def decode_request(
    line: bytes | str, limits: Limits | None = None
) -> tuple[int, Request]:
    """Strictly decode one request line, enforcing frame byte and nesting limits."""
    lim = limits if limits is not None else Limits()
    trimmed = _check_frame(line, lim)
    obj = _parse_object_line(trimmed, max_depth=lim.max_depth, context="invalid request")

    v = _req_key(obj, "v", "request")
    _check_version(v)
    req_id = _check_id(_req_key(obj, "id", "request"))
    op = _req_str(obj, "op", "request")
    ctx = f"{op} request"
    head = {"v", "id", "op"}

    if op == "describe":
        _check_allowed_keys(obj, head, ctx)
        return req_id, DescribeRequest()

    if op == "open":
        _check_allowed_keys(
            obj,
            head
            | {
                "seed",
                "nowNs",
                "nodes",
                "urls",
                "dataDir",
                "sharedDir",
                "recordDir",
                "test",
                "bug",
                "restart",
            },
            ctx,
        )
        seed = _req_u64_str(obj, "seed", ctx)
        now_ns = _req_u64_str(obj, "nowNs", ctx)
        nodes = _req_str_list(obj, "nodes", ctx)
        if len(set(nodes)) != len(nodes):
            raise ProtocolError.malformed("open request: 'nodes' has duplicates")
        urls = _req_str_map(obj, "urls", ctx)
        data_dir = _req_str(obj, "dataDir", ctx)
        shared_dir = _req_str(obj, "sharedDir", ctx) if "sharedDir" in obj else None
        record_dir = _req_str(obj, "recordDir", ctx) if "recordDir" in obj else None
        test = _req_non_empty_str(obj, "test", ctx) if "test" in obj else None
        bug_raw = _req_key(obj, "bug", ctx)
        if bug_raw is not None:
            if not isinstance(bug_raw, str):
                raise ProtocolError.malformed("open request: 'bug' must be a string or null")
            if not bug_raw:
                raise ProtocolError.malformed("open request: 'bug' must not be empty")
        restart = _req_bool(obj, "restart", ctx)
        return (
            req_id,
            OpenRequest(
                seed=seed,
                now_ns=now_ns,
                nodes=nodes,
                urls=urls,
                data_dir=data_dir,
                shared_dir=shared_dir,
                record_dir=record_dir,
                test=test,
                bug=bug_raw,
                restart=restart,
            ),
        )

    if op == "act":
        _check_allowed_keys(obj, head | {"node", "nowNs", "action", "schedules"}, ctx)
        node = _req_non_empty_str(obj, "node", ctx)
        now_ns = _req_u64_str(obj, "nowNs", ctx)
        action = _req_key(obj, "action", ctx)
        _validate_value_checked(action, "act.action", max_depth=lim.max_depth)
        schedules = _decode_step_schedules(_req_key(obj, "schedules", ctx))
        return req_id, ActRequest(node=node, now_ns=now_ns, action=action, schedules=schedules)

    if op == "turn":
        _check_allowed_keys(
            obj, head | {"node", "nowNs", "deliver", "timers", "schedules"}, ctx
        )
        node = _req_non_empty_str(obj, "node", ctx)
        now_ns = _req_u64_str(obj, "nowNs", ctx)
        schedules = _decode_step_schedules(_req_key(obj, "schedules", ctx))
        has_deliver = "deliver" in obj
        has_timers = "timers" in obj
        if has_deliver == has_timers:
            raise ProtocolError.malformed(
                "turn request: a turn has exactly one of 'deliver' or 'timers'"
            )
        if has_timers:
            if obj["timers"] is not True:
                raise ProtocolError.malformed("turn request: 'timers' must be true")
            return req_id, TurnRequest(
                node=node, now_ns=now_ns, schedules=schedules, timers=True
            )
        deliver = obj["deliver"]
        if not isinstance(deliver, dict):
            raise ProtocolError.malformed("turn request: 'deliver' must be an object")
        _validate_value_checked(deliver, "turn.deliver", max_depth=lim.max_depth)
        return req_id, TurnRequest(
            node=node, now_ns=now_ns, schedules=schedules, deliver=deliver
        )

    if op == "settle":
        _check_allowed_keys(obj, head | {"node", "nowNs"}, ctx)
        return req_id, SettleRequest(
            node=_req_non_empty_str(obj, "node", ctx),
            now_ns=_req_u64_str(obj, "nowNs", ctx),
        )

    if op == "evict":
        _check_allowed_keys(obj, head | {"node", "nowNs"}, ctx)
        return req_id, EvictRequest(
            node=_req_non_empty_str(obj, "node", ctx),
            now_ns=_req_u64_str(obj, "nowNs", ctx),
        )

    if op == "choices":
        _check_allowed_keys(obj, head | {"nowNs", "calls"}, ctx)
        return req_id, ChoicesRequest(
            now_ns=_req_u64_str(obj, "nowNs", ctx),
            calls=_decode_calls(_req_list(obj, "calls", ctx), "calls"),
        )

    if op == "check":
        _check_allowed_keys(obj, head | {"nowNs", "calls"}, ctx)
        return req_id, CheckRequest(
            now_ns=_req_u64_str(obj, "nowNs", ctx),
            calls=_decode_calls(_req_list(obj, "calls", ctx), "calls"),
        )

    if op == "reply":
        _check_allowed_keys(obj, head | {"node", "nowNs", "calls"}, ctx)
        return req_id, ReplyRequest(
            node=_req_non_empty_str(obj, "node", ctx),
            now_ns=_req_u64_str(obj, "nowNs", ctx),
            calls=_decode_calls(_req_list(obj, "calls", ctx), "calls"),
        )

    if op == "close":
        _check_allowed_keys(obj, head, ctx)
        return req_id, CloseRequest()

    raise ProtocolError.malformed(f"unknown op: {op}")


def decode_reassembled_request(
    frame: bytes | str, limits: Limits | None = None
) -> tuple[int, Request]:
    """Decode a reassembled request frame, enforcing max_depth without the single-line byte cap."""
    lim = limits if limits is not None else Limits()
    raw_len = len(frame.encode("utf-8")) if isinstance(frame, str) else len(frame)
    return decode_request(
        frame,
        Limits(max_frame_bytes=max(lim.max_frame_bytes, raw_len), max_depth=lim.max_depth),
    )


# ---------------------------------------------------------------------------
# Reply encode / decode
# ---------------------------------------------------------------------------


def encode_reply(reply: Reply) -> bytes:
    """Encode a Reply as one JSON line (ending with '\\n') in exact wire field order."""
    _check_id(reply.id)
    if not isinstance(reply.ok, bool):
        raise ProtocolError.malformed("reply: 'ok' must be a boolean")

    commands_out = _encode_commands(reply.commands)
    if reply.state is not UNSET:
        _validate_value_checked(reply.state, "reply.state")
    check_labels(reply.labels)
    if reply.labels and not reply.ok:
        raise ProtocolError.malformed("reply: a failed reply has no 'labels'")

    out: dict[str, Any] = {
        "v": PROTOCOL_VERSION,
        "id": reply.id,
        "ok": reply.ok,
    }

    if reply.ok:
        if reply.error is not None:
            raise ProtocolError.malformed("reply: an ok reply has no 'error'")
        if reply.result is not UNSET and reply.pending:
            raise ProtocolError.malformed(
                "reply: a reply has 'result' or 'pending', not both"
            )
        if reply.result is not UNSET:
            _validate_value_checked(reply.result, "reply.result")
            out["result"] = reply.result
        elif reply.pending:
            out["pending"] = True
    else:
        if reply.result is not UNSET or reply.pending:
            raise ProtocolError.malformed(
                "reply: a failed reply has no 'result' or 'pending'"
            )
        if reply.error is None:
            raise ProtocolError.malformed("reply: a failed reply needs 'error'")
        out["error"] = _encode_reply_error(reply.error)

    out["idle"] = True

    if not isinstance(reply.out, list):
        raise ProtocolError.malformed("reply: 'out' must be a list")
    for idx, msg in enumerate(reply.out):
        _validate_value_checked(msg, f"reply.out[{idx}]")
    out["out"] = list(reply.out)

    out["nextTimerNs"] = (
        None
        if reply.next_timer_ns is None
        else _fmt_u64(reply.next_timer_ns, "reply.nextTimerNs")
    )

    if not isinstance(reply.timers, dict):
        raise ProtocolError.malformed("reply: 'timers' must be a dict")
    timers_out: dict[str, str | None] = {}
    for node_name, t_val in reply.timers.items():
        if not isinstance(node_name, str):
            raise ProtocolError.malformed("reply: timer key must be a string")
        timers_out[node_name] = (
            None if t_val is None else _fmt_u64(t_val, f"reply.timers.{node_name}")
        )
    out["timers"] = timers_out

    out["events"] = [
        _encode_event(ev, f"reply.events[{i}]") for i, ev in enumerate(reply.events)
    ]
    out["done"] = [
        _encode_done_entry(d, f"reply.done[{i}]") for i, d in enumerate(reply.done)
    ]
    out["decisions"] = _encode_stream_decisions(reply.decisions)

    nodes_out: list[dict[str, str]] = []
    for i, node_info in enumerate(reply.nodes):
        if (
            not isinstance(node_info, NodeInfo)
            or not isinstance(node_info.name, str)
            or not node_info.name
        ):
            raise ProtocolError.malformed(f"reply.nodes[{i}]: 'name' must not be empty")
        nodes_out.append({"name": node_info.name})
    out["nodes"] = nodes_out

    if commands_out:
        out["commands"] = commands_out
    if reply.now_ns is not None:
        out["nowNs"] = _fmt_u64(reply.now_ns, "reply.nowNs")
    if reply.state is not UNSET:
        out["state"] = reply.state
    if reply.labels:
        labels_out: list[dict[str, str]] = []
        for label in reply.labels:
            if label.category is None:
                labels_out.append({"tag": label.tag})
            else:
                labels_out.append({"tag": label.tag, "category": label.category})
        out["labels"] = labels_out

    return (_encode_checked(out) + "\n").encode("utf-8")


def decode_reply(line: bytes | str, limits: Limits | None = None) -> Reply:
    """Strictly decode one reply line, enforcing frame byte and nesting limits."""
    lim = limits if limits is not None else Limits()
    trimmed = _check_frame(line, lim)
    obj = _parse_object_line(trimmed, max_depth=lim.max_depth, context="invalid reply")

    allowed = {
        "v",
        "id",
        "ok",
        "result",
        "pending",
        "error",
        "idle",
        "out",
        "nextTimerNs",
        "timers",
        "events",
        "done",
        "decisions",
        "nodes",
        "commands",
        "nowNs",
        "state",
        "labels",
    }
    _check_allowed_keys(obj, allowed, "reply")
    _check_version(_req_key(obj, "v", "reply"))
    reply_id = _check_id(_req_key(obj, "id", "reply"))
    ok = _req_bool(obj, "ok", "reply")
    idle = _req_bool(obj, "idle", "reply")
    if not idle:
        raise ProtocolError.malformed("reply: 'idle' must be true")

    result: JsonValue | UnsetType = UNSET
    pending = False
    error: ReplyError | None = None

    if ok:
        if "error" in obj:
            raise ProtocolError.malformed("reply: an ok reply has no 'error'")
        if "result" in obj and "pending" in obj:
            raise ProtocolError.malformed(
                "reply: a reply has 'result' or 'pending', not both"
            )
        if "result" in obj:
            result = obj["result"]
            _validate_value_checked(result, "reply.result", max_depth=lim.max_depth)
        elif "pending" in obj:
            if obj["pending"] is not True:
                raise ProtocolError.malformed("reply: 'pending' must be true")
            pending = True
    else:
        if "result" in obj or "pending" in obj:
            raise ProtocolError.malformed(
                "reply: a failed reply has no 'result' or 'pending'"
            )
        if "error" not in obj:
            raise ProtocolError.malformed("reply: a failed reply needs 'error'")
        error = _decode_reply_error(obj["error"])

    out_msgs = _req_list(obj, "out", "reply")
    for i, msg in enumerate(out_msgs):
        _validate_value_checked(msg, f"reply.out[{i}]", max_depth=lim.max_depth)

    next_timer_raw = _req_key(obj, "nextTimerNs", "reply")
    if next_timer_raw is None:
        next_timer_ns: int | None = None
    elif isinstance(next_timer_raw, str):
        try:
            next_timer_ns = parse_decimal_u64(next_timer_raw, "reply.nextTimerNs")
        except JsonCodecError as exc:
            raise ProtocolError.malformed(str(exc)) from exc
    else:
        raise ProtocolError.malformed(
            "reply: 'nextTimerNs' must be a decimal u64 string or null"
        )

    timers_raw = _req_dict(obj, "timers", "reply")
    timers: dict[str, int | None] = {}
    for node_name, t_raw in timers_raw.items():
        if t_raw is None:
            timers[node_name] = None
        elif isinstance(t_raw, str):
            try:
                timers[node_name] = parse_decimal_u64(t_raw, f"timers.{node_name}")
            except JsonCodecError as exc:
                raise ProtocolError.malformed(str(exc)) from exc
        else:
            raise ProtocolError.malformed(
                f"reply: timers.{node_name} must be a decimal u64 string or null"
            )

    events = [
        _decode_event(ev, f"reply.events[{i}]")
        for i, ev in enumerate(_req_list(obj, "events", "reply"))
    ]
    done = [
        _decode_done_entry(d, f"reply.done[{i}]")
        for i, d in enumerate(_req_list(obj, "done", "reply"))
    ]
    decisions = _decode_stream_decisions(_req_key(obj, "decisions", "reply"))

    nodes: list[NodeInfo] = []
    for i, n_raw in enumerate(_req_list(obj, "nodes", "reply")):
        ctx = f"reply.nodes[{i}]"
        if not isinstance(n_raw, dict):
            raise ProtocolError.malformed(f"{ctx}: must be an object")
        _check_allowed_keys(n_raw, {"name"}, ctx)
        nodes.append(NodeInfo(name=_req_non_empty_str(n_raw, "name", ctx)))

    commands: list[Command] = []
    if "commands" in obj:
        commands = _decode_commands(_req_list(obj, "commands", "reply"))

    now_ns = _req_u64_str(obj, "nowNs", "reply") if "nowNs" in obj else None

    state: JsonValue | UnsetType = UNSET
    if "state" in obj:
        state = obj["state"]
        _validate_value_checked(state, "reply.state", max_depth=lim.max_depth)

    labels: list[Label] = []
    if "labels" in obj:
        raw_labels = _req_list(obj, "labels", "reply")
        for i, lbl_raw in enumerate(raw_labels):
            ctx = f"reply.labels[{i}]"
            if not isinstance(lbl_raw, dict):
                raise ProtocolError.malformed(f"{ctx}: must be an object")
            _check_allowed_keys(lbl_raw, {"tag", "category"}, ctx)
            tag = _req_str(lbl_raw, "tag", ctx)
            category: str | None = None
            if "category" in lbl_raw:
                cat_raw = lbl_raw["category"]
                if not isinstance(cat_raw, str):
                    raise ProtocolError.malformed(
                        "reply: a label's 'category' must be a string, not null"
                    )
                category = cat_raw
            label = Label(tag=tag, category=category)
            label.validate()
            labels.append(label)
        check_labels(labels)
        if labels and not ok:
            raise ProtocolError.malformed("reply: a failed reply has no 'labels'")

    return Reply(
        id=reply_id,
        ok=ok,
        result=result,
        pending=pending,
        error=error,
        out=out_msgs,
        next_timer_ns=next_timer_ns,
        timers=timers,
        events=events,
        done=done,
        decisions=decisions,
        nodes=nodes,
        commands=commands,
        now_ns=now_ns,
        state=state,
        labels=labels,
    )


def decode_reassembled_reply(
    frame: bytes | str, limits: Limits | None = None
) -> Reply:
    """Decode a reassembled reply frame, enforcing max_depth without the single-line byte cap."""
    lim = limits if limits is not None else Limits()
    raw_len = len(frame.encode("utf-8")) if isinstance(frame, str) else len(frame)
    return decode_reply(
        frame,
        Limits(max_frame_bytes=max(lim.max_frame_bytes, raw_len), max_depth=lim.max_depth),
    )


# ---------------------------------------------------------------------------
# Chunking and Reassembly
# ---------------------------------------------------------------------------


def _strict_base64_decode(text: str) -> bytes | None:
    if not text:
        return b""
    if len(text) % 4 != 0:
        return None
    length = len(text)
    for i, ch in enumerate(text):
        if ch == "=":
            if i == length - 1:
                continue
            if i == length - 2 and text[length - 1] == "=":
                continue
            return None
        if ch not in _BASE64_CHARS:
            return None
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except Exception:
        return None


def encode_chunked_frame(
    frame: bytes, stream_id: int, limits: Limits | None = None
) -> list[bytes]:
    """Split a frame exceeding limits.max_frame_bytes into v4 base64 chunk lines."""
    lim = limits if limits is not None else Limits()
    _check_id(stream_id)
    if len(frame) <= lim.max_frame_bytes:
        return [bytes(frame)]
    if lim.max_frame_bytes <= _CHUNK_OVERHEAD + 4:
        raise ProtocolError.frame_too_large(len(frame), lim.max_frame_bytes)
    max_b64 = lim.max_frame_bytes - _CHUNK_OVERHEAD
    raw_per_chunk = (max_b64 // 4) * 3
    if raw_per_chunk == 0:
        raise ProtocolError.frame_too_large(len(frame), lim.max_frame_bytes)
    total = (len(frame) + raw_per_chunk - 1) // raw_per_chunk
    if total > MAX_U32:
        raise ProtocolError.malformed("frame requires too many chunks")

    lines: list[bytes] = []
    stream_id_str = str(stream_id)
    for seq, offset in enumerate(range(0, len(frame), raw_per_chunk)):
        part = frame[offset : offset + raw_per_chunk]
        encoded_part = base64.b64encode(part).decode("ascii")
        envelope = {
            "v": PROTOCOL_VERSION,
            "chunk": {
                "id": stream_id_str,
                "seq": seq,
                "total": total,
                "data": encoded_part,
            },
        }
        line = (_encode_checked(envelope) + "\n").encode("utf-8")
        if len(line) > lim.max_frame_bytes:
            raise ProtocolError.frame_too_large(len(line), lim.max_frame_bytes)
        lines.append(line)
    return lines


@dataclass(slots=True)
class _PartialFrame:
    total: int
    received: int
    bytes_len: int
    parts: list[bytes | None]


class FrameReassembler:
    """Pure, I/O-free reassembler for chunked host-protocol v4 frames."""

    def __init__(
        self,
        limits: Limits | None = None,
        max_reassembled_bytes: int = DEFAULT_MAX_REASSEMBLED_BYTES,
    ) -> None:
        self._limits = limits if limits is not None else Limits()
        self._max_reassembled_bytes = max_reassembled_bytes
        self._total_in_flight_bytes = 0
        self._in_flight: dict[int, _PartialFrame] = {}

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)

    def check_eof(self) -> None:
        """Raise ProtocolError if any partial chunked stream remains open at EOF."""
        if self._in_flight:
            raise ProtocolError.malformed("truncated chunked frame at EOF")

    def _remove_stream(self, stream_id: int) -> _PartialFrame | None:
        removed = self._in_flight.pop(stream_id, None)
        if removed is not None:
            self._total_in_flight_bytes = max(
                0, self._total_in_flight_bytes - removed.bytes_len
            )
        return removed

    def push_line(self, line: bytes) -> bytes | None:
        """Feed one raw wire line; return a complete frame or None if more chunks are needed."""
        trimmed = _check_frame(line, self._limits)
        try:
            parsed = parse_json(trimmed, max_depth=self._limits.max_depth)
        except JsonCodecError:
            return bytes(line)

        if not isinstance(parsed, dict) or "chunk" not in parsed:
            return bytes(line)

        _check_allowed_keys(parsed, {"v", "chunk"}, "chunk")
        _check_version(_req_key(parsed, "v", "chunk"))
        chunk_obj = _req_dict(parsed, "chunk", "chunk")
        _check_allowed_keys(chunk_obj, {"id", "seq", "total", "data"}, "chunk")
        stream_id = _check_id(_req_u64_str(chunk_obj, "id", "chunk"))
        seq = _req_int(chunk_obj, "seq", "chunk", 0, MAX_U32)
        total = _req_int(chunk_obj, "total", "chunk", 0, MAX_U32)
        data_b64 = _req_str(chunk_obj, "data", "chunk")

        if total == 0:
            raise ProtocolError.malformed("chunk: 'total' must be at least 1")
        max_chunks = min(MAX_CHUNKS_PER_FRAME, max(1, self._max_reassembled_bytes))
        if total > max_chunks:
            raise ProtocolError.malformed(
                f"chunk: 'total' {total} exceeds limit {max_chunks}"
            )
        if seq >= total:
            raise ProtocolError.malformed(
                f"chunk: seq {seq} is out of range for total {total}"
            )

        decoded = _strict_base64_decode(data_b64)
        if decoded is None:
            raise ProtocolError.malformed("chunk: invalid base64 payload")
        if total > 1 and len(decoded) == 0:
            raise ProtocolError.malformed("chunk: empty payload in multi-chunk frame")

        if stream_id not in self._in_flight and len(self._in_flight) >= MAX_IN_FLIGHT_STREAMS:
            raise ProtocolError.malformed(
                f"chunk: too many concurrent in-flight streams (limit {MAX_IN_FLIGHT_STREAMS})"
            )

        existing = self._in_flight.get(stream_id)
        if existing is not None:
            if existing.total != total:
                prev_total = existing.total
                self._remove_stream(stream_id)
                raise ProtocolError.malformed(
                    f"chunk: stream {stream_id} changed total from {prev_total} to {total}"
                )
            if existing.parts[seq] is not None:
                self._remove_stream(stream_id)
                raise ProtocolError.malformed(
                    f"chunk: duplicate seq {seq} for stream {stream_id}"
                )

        next_total_bytes = self._total_in_flight_bytes + len(decoded)
        if next_total_bytes > self._max_reassembled_bytes:
            self._remove_stream(stream_id)
            raise ProtocolError.frame_too_large(
                next_total_bytes, self._max_reassembled_bytes
            )

        if existing is None:
            existing = _PartialFrame(
                total=total,
                received=0,
                bytes_len=0,
                parts=[None] * total,
            )
            self._in_flight[stream_id] = existing

        existing.bytes_len += len(decoded)
        self._total_in_flight_bytes = next_total_bytes
        existing.parts[seq] = decoded
        existing.received += 1

        if existing.received < existing.total:
            return None

        finished = self._remove_stream(stream_id)
        assert finished is not None
        return b"".join(part for part in finished.parts if part is not None)


# ---------------------------------------------------------------------------
# Best-effort reply id extraction (matching tear_protocol::reply_id)
# ---------------------------------------------------------------------------


def extract_reply_id(line: bytes | str) -> int | None:
    """Extract a valid top-level integer 'id' from a raw frame line, or None."""
    try:
        text = (
            bytes(line).decode("utf-8")
            if isinstance(line, (bytes, bytearray, memoryview))
            else line
        )
    except UnicodeDecodeError:
        return None

    class _DupIdDict(dict[str, Any]):
        pass

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        id_count = 0
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k == "id":
                id_count += 1
            out[k] = v
        if id_count > 1:
            return _DupIdDict(out)
        return out

    try:
        parsed = json.loads(text, object_pairs_hook=_pairs_hook)
    except Exception:
        return None

    if isinstance(parsed, _DupIdDict) or not isinstance(parsed, dict) or "id" not in parsed:
        return None
    val = parsed["id"]
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    if val < 0 or val > MAX_ID:
        return None
    return int(val)


__all__ = [
    "ActRequest",
    "CheckRequest",
    "ChoiceWire",
    "ChoicesRequest",
    "ChoicesResult",
    "CloseRequest",
    "Command",
    "CoverRequirement",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_FRAME_BYTES",
    "DEFAULT_MAX_REASSEMBLED_BYTES",
    "DescribeRequest",
    "DescribeResult",
    "DoneEntry",
    "EnvCommand",
    "ErrorKind",
    "Event",
    "EvictRequest",
    "ExactChoiceWire",
    "FailureWire",
    "FrameReassembler",
    "GeneratedChoiceWire",
    "HeaderValue",
    "Hello",
    "Label",
    "Limits",
    "MAX_CHUNKS_PER_FRAME",
    "MAX_ID",
    "MAX_IN_FLIGHT_STREAMS",
    "MAX_LABELS_PER_CHECK",
    "MAX_LABEL_CATEGORY_BYTES",
    "MAX_LABEL_TAG_BYTES",
    "MAX_PCT_DEPTH",
    "NodeInfo",
    "OpenCall",
    "OpenRequest",
    "PROTOCOL_VERSION",
    "ProtocolError",
    "ProtocolErrorKind",
    "ReplayDecision",
    "ReplaySchedule",
    "Reply",
    "ReplyError",
    "ReplyRequest",
    "Request",
    "Schedule",
    "ScheduleDecision",
    "ScheduleKind",
    "ScheduleLog",
    "SendCommand",
    "ServiceReplyCommand",
    "SettleRequest",
    "StepSchedules",
    "StrategySchedule",
    "StreamDecisions",
    "TestInfo",
    "TurnRequest",
    "UNSET",
    "UnsetType",
    "check_cover",
    "check_labels",
    "check_reply_labels",
    "decode_choices_result",
    "decode_describe_result",
    "decode_hello",
    "decode_reassembled_reply",
    "decode_reassembled_request",
    "decode_reply",
    "decode_request",
    "encode_choice",
    "encode_choices_result",
    "encode_chunked_frame",
    "encode_describe_result",
    "encode_hello",
    "encode_reply",
    "encode_request",
    "encode_test_info",
    "extract_reply_id",
]
