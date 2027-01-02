"""High-level `Test`, `World`, `Choice`, `Env`, `Sent`, and `HostEvent` API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass
import math
from typing import Any, ClassVar, Generic, Literal, NoReturn, TypeVar, cast

from .failure import HostError, TestFailure
from .gen import GenDesc
from .json_codec import (
    U64_MAX,
    JsonCodecError,
    JsonDepthError,
    JsonValue,
    normalize_app_json,
)
from .wire import (
    MAX_LABEL_CATEGORY_BYTES,
    MAX_LABEL_TAG_BYTES,
    MAX_LABELS_PER_CHECK,
    MAX_U32,
    ChoiceWire,
    Command,
    EnvCommand,
    ExactChoiceWire,
    FailureWire,
    GeneratedChoiceWire,
    Label,
    OpenCall,
    ServiceReplyCommand,
    TestInfo,
)
from .host import Host

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT")

_Mode = Literal["idle", "act", "check"]


def _readonly_error(mode: str) -> NoReturn:
    raise HostError.defect(f"{mode} is read-only")


class _ReadOnlyList(list[Any]):
    """Read-only `list` view that rejects in-place mutations during `check`/`choices`."""

    __slots__ = ("_readonly_mode",)

    def __init__(self, items: Iterable[Any], mode: str) -> None:
        super().__init__(items)
        self._readonly_mode = mode

    def _forbid(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        _readonly_error(self._readonly_mode)

    __setitem__ = _forbid  # type: ignore[assignment]
    __delitem__ = _forbid
    append = _forbid
    clear = _forbid
    extend = _forbid
    insert = _forbid
    pop = _forbid
    remove = _forbid
    reverse = _forbid
    sort = _forbid  # type: ignore[assignment]
    __iadd__ = _forbid
    __imul__ = _forbid

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        out: list[Any] = []
        memo[id(self)] = out
        for item in self:
            out.append(copy.deepcopy(item, memo))
        return out


class _ReadOnlyDict(dict[Any, Any]):
    """Read-only `dict` view that rejects in-place mutations during `check`/`choices`."""

    __slots__ = ("_readonly_mode",)

    def __init__(self, items: Iterable[tuple[Any, Any]], mode: str) -> None:
        super().__init__(items)
        self._readonly_mode = mode

    def _forbid(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        _readonly_error(self._readonly_mode)

    __setitem__ = _forbid
    __delitem__ = _forbid
    clear = _forbid
    pop = _forbid  # type: ignore[assignment]
    popitem = _forbid
    setdefault = _forbid  # type: ignore[assignment]
    update = _forbid  # type: ignore[assignment]
    __ior__ = _forbid  # type: ignore[assignment]

    def __copy__(self) -> dict[Any, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        memo[id(self)] = out
        for k, v in self.items():
            out[copy.deepcopy(k, memo)] = copy.deepcopy(v, memo)
        return out


class _ReadOnlySet(set[Any]):
    """Read-only `set` view that rejects in-place mutations during `check`/`choices`."""

    __slots__ = ("_readonly_mode",)

    def __init__(self, items: Iterable[Any], mode: str) -> None:
        super().__init__(items)
        self._readonly_mode = mode

    def _forbid(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        _readonly_error(self._readonly_mode)

    add = _forbid
    clear = _forbid
    discard = _forbid
    pop = _forbid
    remove = _forbid
    update = _forbid
    intersection_update = _forbid
    difference_update = _forbid
    symmetric_difference_update = _forbid
    __ior__ = _forbid
    __iand__ = _forbid
    __isub__ = _forbid
    __ixor__ = _forbid

    def __copy__(self) -> set[Any]:
        return set(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> set[Any]:
        out: set[Any] = set()
        memo[id(self)] = out
        for item in self:
            out.add(copy.deepcopy(item, memo))
        return out


def _freeze_state(value: Any, mode: str, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively wrap built-in mutable containers in read-only subclasses."""
    vtype = type(value)
    if vtype is list:
        memo = {} if _memo is None else _memo
        vid = id(value)
        if vid in memo:
            return memo[vid]
        ro_list = _ReadOnlyList((), mode)
        memo[vid] = ro_list
        for item in value:
            list.append(ro_list, _freeze_state(item, mode, memo))
        return ro_list
    if vtype is dict:
        memo = {} if _memo is None else _memo
        vid = id(value)
        if vid in memo:
            return memo[vid]
        ro_dict = _ReadOnlyDict((), mode)
        memo[vid] = ro_dict
        for k, v in value.items():
            dict.__setitem__(ro_dict, k, _freeze_state(v, mode, memo))
        return ro_dict
    if vtype is set:
        return _ReadOnlySet(value, mode)
    if vtype is tuple:
        memo = {} if _memo is None else _memo
        return tuple(_freeze_state(item, mode, memo) for item in value)
    return value


def _state_equals(
    before: Any, after: Any, _seen: set[tuple[int, int]] | None = None
) -> bool:
    """Compare trial state before and after a read-only hook, including custom objects."""
    if before is after:
        return True
    if isinstance(before, float) and isinstance(after, float):
        if math.isnan(before) and math.isnan(after):
            return True
    seen = set() if _seen is None else _seen
    pair = (id(before), id(after))
    if pair in seen:
        return True
    seen.add(pair)

    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            _state_equals(x, y, seen) for x, y in zip(before, after, strict=True)
        )
    if isinstance(before, tuple) and isinstance(after, tuple) and type(before) is type(after):
        return len(before) == len(after) and all(
            _state_equals(x, y, seen) for x, y in zip(before, after, strict=True)
        )
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        if len(before) != len(after):
            return False
        for k, v in before.items():
            if k not in after or not _state_equals(v, after[k], seen):
                return False
        return True
    if isinstance(before, set) and isinstance(after, set):
        return bool(before == after)

    if type(before) is type(after) and getattr(type(before), "__eq__", None) is object.__eq__:
        b_dict = getattr(before, "__dict__", None)
        a_dict = getattr(after, "__dict__", None)
        if isinstance(b_dict, dict) and isinstance(a_dict, dict):
            return _state_equals(b_dict, a_dict, seen)
        return True

    try:
        return bool(before == after)
    except Exception:  # noqa: BLE001
        return True


def _validate_weight(weight: int | None) -> int | None:
    if weight is None:
        return None
    if isinstance(weight, bool) or not isinstance(weight, int) or weight < 1 or weight > MAX_U32:
        raise ValueError(f"a choice's weight must be an integer in 1..{MAX_U32}, got {weight!r}")
    return int(weight)


@dataclass(slots=True)
class HostEvent:
    """A history entry recorded during a step via `World.emit`."""

    name: str
    data: JsonValue = None


@dataclass(frozen=True, slots=True)
class Sent:
    """One send recorded by `World.send`, passed to `Test.reply` when its reply arrives."""

    id: str
    step: int
    host: str
    action: JsonValue


class Choice(Generic[ActionT]):
    """One weighted choice offered by `Test.choices`: an exact action or a named generator."""

    __slots__ = ("_kind", "_action", "_name", "_gen", "_weight")

    def __init__(
        self,
        *,
        kind: Literal["exact", "generated"],
        action: Any = None,
        name: str | None = None,
        gen: GenDesc | None = None,
        weight: int | None = None,
    ) -> None:
        self._kind: Literal["exact", "generated"] = kind
        self._action: Any = action
        self._name: str | None = name
        self._gen: GenDesc | None = gen
        self._weight: int | None = _validate_weight(weight)

    @property
    def kind(self) -> Literal["exact", "generated"]:
        return self._kind

    @property
    def weight(self) -> int | None:
        return self._weight

    @property
    def action(self) -> ActionT:
        if self._kind != "exact":
            raise AttributeError("generated Choice has no exact 'action'")
        return cast(ActionT, self._action)

    @property
    def name(self) -> str:
        if self._kind != "generated" or self._name is None:
            raise AttributeError("exact Choice has no generated 'name'")
        return self._name

    @property
    def gen(self) -> GenDesc:
        if self._kind != "generated" or self._gen is None:
            raise AttributeError("exact Choice has no 'gen'")
        return self._gen

    @classmethod
    def exact(cls, action: ActionT, weight: int | None = None) -> Choice[ActionT]:
        """Offer an exact JSON-serializable action."""
        return cls(kind="exact", action=action, weight=weight)

    @classmethod
    def generated(
        cls, name: str, gen: GenDesc, weight: int | None = None
    ) -> Choice[Any]:
        """Offer actions drawn from `gen`, named `name` on tear's tape."""
        if not isinstance(name, str) or not name:
            raise ValueError("a generated choice's name must not be empty")
        if not isinstance(gen, GenDesc):
            raise TypeError(f"Choice.generated expects GenDesc, got {type(gen).__name__}")
        return cls(kind="generated", name=name, gen=gen, weight=weight)

    def with_weight(self, weight: int) -> Choice[ActionT]:
        """Return a copy of this choice with relative `weight` (>= 1)."""
        checked = _validate_weight(weight)
        return Choice(
            kind=self._kind,
            action=self._action,
            name=self._name,
            gen=self._gen,
            weight=checked,
        )

    def to_wire(self) -> ChoiceWire:
        """Convert this choice to its protocol v4 `ChoiceWire` form."""
        weight = self._weight
        if weight is not None and (
            isinstance(weight, bool) or not isinstance(weight, int) or weight < 1 or weight > MAX_U32
        ):
            raise TestFailure.assert_("choices", "a choice's weight must be at least 1")
        if self._kind == "exact":
            try:
                norm_action = normalize_app_json(self._action)
            except (JsonCodecError, JsonDepthError) as exc:
                raise TestFailure.assert_("choices", f"invalid action: {exc}") from exc
            return ExactChoiceWire(action=norm_action, weight=weight)
        if not self._name:
            raise TestFailure.assert_(
                "choices", "a generated choice's name must not be empty"
            )
        if self._gen is None:
            raise TestFailure.assert_(
                "choices", "a generated choice needs a generator"
            )
        return GeneratedChoiceWire(
            name=self._name,
            gen=self._gen.to_dict(),
            weight=weight,
        )

    def __repr__(self) -> str:
        if self._kind == "exact":
            return f"Choice.exact({self._action!r}, weight={self._weight!r})"
        return f"Choice.generated({self._name!r}, {self._gen!r}, weight={self._weight!r})"


@dataclass(slots=True)
class _RecordedSend:
    host: str
    action: JsonValue
    id: str


@dataclass(slots=True)
class _RecordedCommand:
    command: Command


_RecordedItem = _RecordedSend | _RecordedCommand


class _Recorder:
    """Internal per-trial hook recorder shared by `World`, `Env`, and `_Trial`."""

    __slots__ = (
        "mode",
        "commands",
        "error",
        "defect",
        "labels",
        "label_keys",
        "sends",
        "events",
        "reported_events",
    )

    def __init__(self) -> None:
        self.mode: _Mode = "idle"
        self.commands: list[_RecordedItem] = []
        self.error: FailureWire | None = None
        self.defect: str | None = None
        self.labels: list[Label] = []
        self.label_keys: set[tuple[str, str]] = set()
        self.sends: dict[str, int] = {}
        self.events: list[HostEvent] = []
        self.reported_events: int = 0

    def begin_act(self) -> None:
        self.mode = "act"
        self.commands.clear()
        self.error = None
        self.defect = None

    def begin_check(self) -> None:
        self.mode = "check"
        self.labels.clear()
        self.label_keys.clear()
        self.error = None
        self.defect = None

    def finish(self) -> None:
        self.mode = "idle"

    def take_error(self) -> FailureWire | None:
        err = self.error
        self.error = None
        return err

    def take_defect(self) -> str | None:
        defect = self.defect
        self.defect = None
        return defect

    def fail(self, failure: FailureWire) -> None:
        if self.error is None:
            self.error = failure

    def fail_defect(self, message: str) -> None:
        if self.defect is None:
            self.defect = message

    def act_only(self, what: str) -> bool:
        if self.mode == "act":
            return True
        self.fail(FailureWire(name="act", message=f"{what} is only for act"))
        return False

    def collect_label(self, tag: str, category: str) -> None:
        if self.mode != "check":
            self.fail_defect("collect is only available in check")
            return
        if (
            not isinstance(tag, str)
            or not tag
            or len(tag.encode("utf-8")) > MAX_LABEL_TAG_BYTES
        ):
            self.fail_defect(
                f"collect: tag must be a non-empty string up to {MAX_LABEL_TAG_BYTES} bytes"
            )
            return
        if (
            not isinstance(category, str)
            or not category
            or len(category.encode("utf-8")) > MAX_LABEL_CATEGORY_BYTES
        ):
            self.fail_defect(
                f"collect: category must be a non-empty string up to {MAX_LABEL_CATEGORY_BYTES} bytes"
            )
            return
        key = (category, tag)
        if key in self.label_keys:
            return
        if len(self.labels) >= MAX_LABELS_PER_CHECK:
            self.fail_defect(
                f"collect: more than {MAX_LABELS_PER_CHECK} labels in one check"
            )
            return
        self.label_keys.add(key)
        self.labels.append(Label.in_category(category, tag))

    def take_events(self) -> list[HostEvent]:
        out = self.events[self.reported_events :]
        self.reported_events = len(self.events)
        return list(out)

    def clear_step_events(self) -> None:
        self.events.clear()
        self.reported_events = 0


class Env:
    """Environment-change commands recorded during `Test.act`."""

    __slots__ = ("_recorder",)

    def __init__(self, recorder: _Recorder) -> None:
        self._recorder = recorder

    def hold(self, link: str) -> None:
        """Hold traffic on `link`."""
        self._record({"kind": "hold", "link": link})

    def release(self, link: str) -> None:
        """Release a previously held `link`."""
        self._record({"kind": "release", "link": link})

    def advance(self, ms: int) -> None:
        """Advance virtual time by `ms` milliseconds."""
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0 or ms > U64_MAX:
            raise ValueError(f"env.advance: ms must be an integer in 0..{U64_MAX}, got {ms!r}")
        self._record({"kind": "advance", "by": {"ms": int(ms)}})

    def cut(self, link: str) -> None:
        """Cut the link `"from>to"`."""
        if ">" in link:
            src, dst = link.split(">", 1)
        else:
            src, dst = link, ""
        self._record({"kind": "cut", "between": [src, dst]})

    def restart(self, host: str) -> None:
        """Restart `host`."""
        self._record({"kind": "restart", "host": host})

    def evict(self, node: str) -> None:
        """Evict `node`."""
        self._record({"kind": "evict", "node": node})

    def _record(self, action: dict[str, JsonValue]) -> None:
        if not self._recorder.act_only("env"):
            return
        try:
            normalized = normalize_app_json(action)
        except (JsonCodecError, JsonDepthError) as exc:
            self._recorder.fail(
                FailureWire(name="env", message=f"invalid env change: {exc}")
            )
            return
        assert isinstance(normalized, dict)
        self._recorder.commands.append(_RecordedCommand(EnvCommand(action=normalized)))


class World(Generic[StateT]):
    """Trial view passed to `choices`, `act`, `reply`, and `check`."""

    __slots__ = (
        "_state",
        "_readonly_mode",
        "step",
        "seed",
        "bug",
        "now_ns",
        "snapshots",
        "calls",
        "env",
        "_apps",
        "_recorder",
        "_services",
    )

    def __init__(
        self,
        *,
        state: StateT,
        step: int,
        seed: int,
        bug: str | None,
        now_ns: int,
        snapshots: dict[str, JsonValue],
        calls: list[OpenCall],
        apps: dict[str, Any],
        recorder: _Recorder,
        services: set[str],
        readonly_mode: str | None = None,
    ) -> None:
        self._state: StateT = (
            cast(StateT, _freeze_state(state, readonly_mode))
            if readonly_mode is not None
            else state
        )
        self._readonly_mode: str | None = readonly_mode
        self.step: int = step
        self.seed: int = seed
        self.bug: str | None = bug
        self.now_ns: int = now_ns
        self.snapshots: dict[str, JsonValue] = snapshots
        self.calls: list[OpenCall] = calls
        self.env: Env = Env(recorder)
        self._apps: dict[str, Any] = apps
        self._recorder: _Recorder = recorder
        self._services: set[str] = services

    @property
    def state(self) -> StateT:
        return self._state

    @state.setter
    def state(self, value: StateT) -> None:
        if self._readonly_mode is not None:
            raise HostError.defect(f"{self._readonly_mode} is read-only")
        self._state = value

    def app(self, host: str) -> Any:
        """Return the live app instance opened by `host`."""
        if host not in self._apps:
            raise HostError.defect(f"no host {host!r} in this trial")
        return self._apps[host]

    def snapshot(self, host: str) -> JsonValue | None:
        """Return the last snapshot observed from `host`, or None."""
        return self.snapshots.get(host)

    @property
    def events(self) -> list[HostEvent]:
        """Return all events emitted during the current step."""
        return list(self._recorder.events)

    def emit(self, name: str, data: JsonValue = None) -> None:
        """Record a history entry for the current step."""
        if not isinstance(name, str) or not name:
            raise ValueError("emit needs a non-empty name")
        norm_data = None if data is None else normalize_app_json(data)
        self._recorder.events.append(HostEvent(name=name, data=norm_data))

    def collect(self, tag: str, category: str = "events") -> None:
        """Record a coverage label (only valid inside `Test.check`)."""
        self._recorder.collect_label(tag, category)

    def send(self, host: str, action: JsonValue) -> Sent:
        """Schedule `action` to be sent to local `host` (only valid inside `Test.act`)."""
        if not self._recorder.act_only("send"):
            return Sent(id="", step=self.step, host=host, action=None)
        if host not in self._apps:
            self._recorder.fail(
                FailureWire(name="act", message=f"send: no host {host!r}")
            )
            return Sent(id="", step=self.step, host=host, action=None)
        try:
            norm_action = normalize_app_json(action)
        except (JsonCodecError, JsonDepthError) as exc:
            self._recorder.fail(
                FailureWire(name="act", message=f"send: the action isn't JSON: {exc}")
            )
            return Sent(id="", step=self.step, host=host, action=None)
        count = self._recorder.sends.get(host, 0) + 1
        self._recorder.sends[host] = count
        send_id = f"{host}#{count}"
        self._recorder.commands.append(
            _RecordedSend(host=host, action=norm_action, id=send_id)
        )
        return Sent(id=send_id, step=self.step, host=host, action=norm_action)

    def reply_service(self, service: str, call: str, part: JsonValue) -> None:
        """Answer an open stand-in service `call` with one reply `part` (only valid in `Test.act`)."""
        if not self._recorder.act_only("reply_service"):
            return
        if service not in self._services:
            self._recorder.fail(
                FailureWire(
                    name="act",
                    message=f"reply_service: {service!r} is not a declared service",
                )
            )
            return
        if not isinstance(call, str) or not call:
            self._recorder.fail(
                FailureWire(
                    name="act",
                    message="reply_service: the call id must not be empty",
                )
            )
            return
        try:
            norm_part = normalize_app_json(part)
        except (JsonCodecError, JsonDepthError) as exc:
            self._recorder.fail(
                FailureWire(
                    name="act",
                    message=f"reply_service: the part isn't JSON: {exc}",
                )
            )
            return
        self._recorder.commands.append(
            _RecordedCommand(
                ServiceReplyCommand(service=service, call=call, part=norm_part)
            )
        )


class Test(Generic[StateT, ActionT]):
    """A model-based test served by a Python host process."""

    __test__: ClassVar[bool] = False

    def info(self) -> TestInfo:
        """Return test metadata (`hosts` is automatically populated from `self.hosts()`)."""
        raise NotImplementedError

    def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
        """Return the named local hosts this test composes, in declaration order."""
        raise NotImplementedError

    def state(self) -> StateT:
        """Return the trial's initial reference state (default: stateless `None`)."""
        return cast(StateT, None)

    def choices(self, w: World[StateT]) -> Sequence[Choice[ActionT]]:
        """Return the weighted choices available for the next step (empty ends the trial)."""
        raise NotImplementedError

    def act(self, w: World[StateT], action: ActionT) -> None:
        """Record sends, service replies, and environment changes for `action`."""
        raise NotImplementedError

    def reply(self, w: World[StateT], sent: Sent, reply: JsonValue) -> None:
        """Handle one host reply that arrived this step (default: no-op)."""
        return None

    def check(self, w: World[StateT]) -> None:
        """Check read-only invariants at quiet after boot and every step (default: no-op)."""
        return None


def action_tag(action: JsonValue) -> str | None:
    """Extract an action's tag: string value, `kind`/`op`/`type` field, or sole object key."""
    if isinstance(action, str):
        return action if action else None
    if not isinstance(action, dict):
        return None
    for key in ("kind", "op", "type"):
        val = action.get(key)
        if isinstance(val, str) and val:
            return val
    if len(action) == 1:
        sole_key = next(iter(action))
        if isinstance(sole_key, str) and sole_key:
            return sole_key
    return None


__all__ = [
    "ActionT",
    "Choice",
    "Env",
    "HostEvent",
    "Sent",
    "StateT",
    "Test",
    "World",
    "action_tag",
]
