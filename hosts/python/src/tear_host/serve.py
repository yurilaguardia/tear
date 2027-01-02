"""Host protocol v4 serve loop with per-trial persistent asyncio loop and concurrent rounds."""

from __future__ import annotations

import asyncio
import copy
import inspect
import os
import sys
import traceback
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, BinaryIO, NoReturn

from .failure import HostError, TestFailure, is_masked_error, pick_primary_error
from .host import Host, HostCtx, _PendingRound, _cleanup_awaitables
from .json_codec import JsonCodecError, JsonDepthError, JsonValue, normalize_app_json
from .test import (
    Choice,
    HostEvent,
    Sent,
    Test,
    World,
    _RecordedCommand,
    _RecordedItem,
    _RecordedSend,
    _Recorder,
    _state_equals,
    action_tag,
)
from .transport import (
    Duplex,
    FrameTooLargeError,
    StreamDuplex,
    dial_transport,
    open_transport,
)
from .wire import (
    UNSET,
    ActRequest,
    CheckRequest,
    ChoicesRequest,
    ChoicesResult,
    ChoiceWire,
    CloseRequest,
    Command,
    DescribeRequest,
    DescribeResult,
    EnvCommand,
    ErrorKind,
    Event,
    EvictRequest,
    FailureWire,
    FrameReassembler,
    Label,
    Limits,
    OpenCall,
    OpenRequest,
    ProtocolError,
    ProtocolErrorKind,
    Reply,
    ReplyError,
    ReplyRequest,
    Schedule,
    ServiceReplyCommand,
    SettleRequest,
    TestInfo,
    TurnRequest,
    UnsetType,
    check_cover,
    decode_reassembled_request,
    encode_choices_result,
    encode_chunked_frame,
    encode_describe_result,
    encode_reply,
    encode_test_info,
    extract_reply_id,
)


_SERVE_FILE = os.path.abspath(__file__)

_FOREIGN_FUTURE_MSG = (
    "Host hook returned an asyncio Future attached to another event loop; "
    "declare the hook as 'async def' to call asyncio.gather/create_task/get_running_loop"
)


async def _await_any(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


def _frame_position(tb: TracebackType) -> str | None:
    code = tb.tb_frame.f_code
    filename = os.path.basename(code.co_filename)
    if not filename:
        return None
    lineno: int | None = tb.tb_lineno
    col: int | None = None
    idx = tb.tb_lasti // 2
    if idx >= 0:
        positions = list(code.co_positions())
        if idx < len(positions):
            pos_line, _end_line, pos_col, _end_col = positions[idx]
            if pos_line is not None:
                lineno = pos_line
            col = pos_col
    if lineno is None:
        return None
    if col is not None:
        return f"{filename}:{lineno}:{col}"
    return f"{filename}:{lineno}"


def _assertion_location(exc: BaseException) -> str | None:
    tb = exc.__traceback__
    if tb is None:
        return None
    frames: list[TracebackType] = []
    cur: TracebackType | None = tb
    while cur is not None:
        frames.append(cur)
        cur = cur.tb_next

    start = 0
    while start < len(frames) and os.path.abspath(
        frames[start].tb_frame.f_code.co_filename
    ) == _SERVE_FILE:
        start += 1
    user_frames = frames[start:] if start < len(frames) else [frames[-1]]

    parts: list[str] = []
    for frame_tb in user_frames:
        pos = _frame_position(frame_tb)
        if pos is not None:
            parts.append(pos)
    if not parts:
        return None
    return ">".join(parts)


def _plain_assertion_failure(tag: str, exc: AssertionError) -> TestFailure:
    loc = _assertion_location(exc)
    name = f"{tag}:{loc}" if loc else tag
    return TestFailure.assert_(name, str(exc) or "assertion failed")


def _call_sync_test_hook(
    hook_name: str, fn: Callable[..., Any], *args: Any
) -> Any:
    value = fn(*args)
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise HostError.defect(
            f"Test.{hook_name} returned an awaitable; Test hooks must be synchronous"
        )
    return value


def _configure_line_buffering() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(line_buffering=True)
            except (OSError, ValueError):
                pass


def _flush_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
        except (OSError, ValueError):
            pass


@dataclass(slots=True)
class _ActOutcome:
    result: JsonValue
    commands: list[Command]


@dataclass(slots=True)
class _QueuedAct:
    id: int
    action: JsonValue
    now_ns: int


def _check_command_order(recorded: Sequence[_RecordedItem], *, concurrent: bool) -> None:
    """Refuse command orders a local host cannot preserve."""
    last_send = -1
    for idx, item in enumerate(recorded):
        if isinstance(item, _RecordedSend):
            last_send = idx
    if last_send < 0:
        return

    if concurrent and any(not isinstance(item, _RecordedSend) for item in recorded):
        raise HostError.defect(
            "act: a concurrent step can't mix host sends with service replies or environment changes"
        )

    for idx, item in enumerate(recorded):
        if (
            isinstance(item, _RecordedCommand)
            and isinstance(item.command, ServiceReplyCommand)
            and last_send > idx
        ):
            raise HostError.defect(
                "act: a local-host step can't send to a host after replying to a service; "
                "send first, or split the action in two"
            )
    for idx, item in enumerate(recorded):
        if (
            isinstance(item, _RecordedCommand)
            and isinstance(item.command, EnvCommand)
            and last_send > idx
        ):
            raise HostError.defect(
                "act: a local-host step can't send to a host after an environment change; "
                "send first, or split the action in two"
            )


def _format_traceback(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def _map_exception(exc: BaseException) -> ReplyError:
    stack = _format_traceback(exc)
    if isinstance(exc, TestFailure):
        return exc.to_reply_error(stack=stack)
    if isinstance(exc, HostError):
        return ReplyError(kind=exc.kind, message=exc.message, stack=stack)
    msg = str(exc) or type(exc).__name__
    return ReplyError(kind=ErrorKind.DEFECT, message=msg, stack=stack)


def _wrap_reply_failure(failure: TestFailure, sent: Sent) -> TestFailure:
    tag = action_tag(sent.action) or sent.host or "reply"
    wire = failure.failure
    wrapped = FailureWire(
        name=wire.name if wire.name else tag,
        message=f"reply to {sent.host}/{tag} (sent in step {sent.step}): {wire.message}",
        expected=wire.expected,
        observed=wire.observed,
        pattern=wire.pattern,
        known_bug=wire.known_bug,
        issue=wire.issue,
    )
    return TestFailure(wrapped)


class _Trial:
    """One live trial of a `Test`, owning its hosts, state, recorder, and persistent asyncio.Runner."""

    def __init__(self, test: Test[Any, Any], info: TestInfo, request: OpenRequest) -> None:
        self._test = test
        self._info = info
        self._has_state_override = type(test).state is not Test.state
        self._runner: asyncio.Runner | None = None
        self._loop_errors: list[BaseException] = []
        self._tasks: list[weakref.ref[asyncio.Task[Any]]] = []
        self._entries: list[tuple[str, Host[Any, Any, Any, Any]]] = []
        self._apps: dict[str, Any] = {}
        self._snapshots: dict[str, JsonValue] = {}
        self._calls: list[OpenCall] = []
        self._pending_replies: list[tuple[Sent, JsonValue]] = []
        self._recorder = _Recorder()
        self._check_labels: list[Label] = []
        self._seed: int = request.seed
        self._bug: str | None = request.bug
        self._now_ns: int = request.now_ns
        self._ctx = HostCtx(
            seed=request.seed,
            now_ns=request.now_ns,
            bug=request.bug,
            services=dict(request.urls),
            data_dir=request.data_dir,
            shared_dir=request.shared_dir,
            record_dir=request.record_dir,
        )
        services: set[str] = set(request.urls.keys())
        if info.services:
            services.update(info.services)
        self._services: set[str] = services
        self._state: Any = None

        declared = test.hosts()
        if not declared:
            raise HostError.defect(f"test {info.id!r} has no hosts")
        for host_name, host_impl in declared.items():
            if not isinstance(host_name, str) or not host_name:
                raise HostError.defect(f"test {info.id!r} has an empty host name")
            self._entries.append((host_name, host_impl))

        try:
            for host_name, host_impl in self._entries:
                app = self._invoke_host_hook(
                    host_impl.open, self._ctx, check_loop_error=False
                )
                self._apps[host_name] = app
                self._check_loop_error()
            self._state = _call_sync_test_hook("state", test.state)
            self._settle_hosts()
            self._observe_hosts()
            self._run_check(step=0)
        except (KeyboardInterrupt, SystemExit):
            self._close_collect()
            raise
        except BaseException as exc:
            close_errors = self._close_collect()
            primary = pick_primary_error([exc, *close_errors])
            assert primary is not None
            if primary is exc:
                raise
            raise primary from exc

    def _ensure_runner(self) -> asyncio.Runner:
        if self._runner is None:
            runner = asyncio.Runner()
            loop = runner.get_loop()
            loop.set_exception_handler(self._on_loop_exception)
            loop.set_task_factory(self._task_factory)
            self._runner = runner
        return self._runner

    def _task_factory(
        self,
        loop: asyncio.AbstractEventLoop,
        coro: Any,
        **kwargs: Any,
    ) -> asyncio.Task[Any]:
        task: asyncio.Task[Any] = asyncio.Task(coro, loop=loop, **kwargs)
        self._tasks.append(weakref.ref(task))
        return task

    def _on_loop_exception(
        self, _loop: asyncio.AbstractEventLoop, context: dict[str, Any]
    ) -> None:
        exc = context.get("exception")
        if exc is None:
            msg = str(context.get("message") or "unhandled event loop error")
            exc = RuntimeError(msg)
        self._loop_errors.append(exc)

    def _take_loop_errors(self) -> list[BaseException]:
        errors = self._loop_errors
        self._loop_errors = []
        return errors

    def _drain_task_errors(self) -> list[BaseException]:
        errors: list[BaseException] = []
        alive: list[weakref.ref[asyncio.Task[Any]]] = []
        for ref in self._tasks:
            task = ref()
            if task is None:
                continue
            if not task.done():
                alive.append(ref)
                continue
            if not task.cancelled() and getattr(task, "_log_traceback", False):
                exc = task.exception()
                if exc is not None:
                    errors.append(exc)
        self._tasks = alive
        return errors

    def _raise_with_loop_errors(self, direct_exc: BaseException) -> NoReturn:
        errors: list[BaseException] = [
            direct_exc,
            *self._take_loop_errors(),
            *self._drain_task_errors(),
        ]
        primary = pick_primary_error(errors)
        assert primary is not None
        if primary is direct_exc:
            raise direct_exc
        raise primary

    def _check_loop_error(self, *, check_tasks: bool = False) -> None:
        errors = self._take_loop_errors()
        if check_tasks or errors:
            errors.extend(self._drain_task_errors())
        primary = pick_primary_error(errors)
        if primary is not None:
            raise primary

    def _check_awaitable_ownership(self, items: Sequence[Any]) -> None:
        loop = self._runner.get_loop() if self._runner is not None else None
        for item in items:
            if asyncio.isfuture(item) and (loop is None or item.get_loop() is not loop):
                _cleanup_awaitables(items)
                raise HostError.defect(_FOREIGN_FUTURE_MSG)

    def _invoke_host_hook(
        self,
        fn: Callable[..., Any],
        *args: Any,
        check_loop_error: bool = True,
        drain_on_error: bool = True,
    ) -> Any:
        if inspect.iscoroutinefunction(fn):
            runner = self._ensure_runner()
            try:
                result = runner.run(fn(*args))
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                if drain_on_error:
                    self._raise_with_loop_errors(exc)
                raise
        else:
            try:
                res = fn(*args)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                converted: BaseException = exc
                if isinstance(exc, RuntimeError):
                    msg = str(exc)
                    if "no running event loop" in msg or "no current event loop" in msg:
                        converted = HostError.defect(
                            f"{exc}; declare the hook as 'async def' to call "
                            "asyncio.get_running_loop/create_task/gather"
                        )
                        converted.__cause__ = exc
                if drain_on_error:
                    self._raise_with_loop_errors(converted)
                if converted is exc:
                    raise
                raise converted from exc

            if not inspect.isawaitable(res):
                result = res
            else:
                items: Sequence[Any] = res.items if isinstance(res, _PendingRound) else (res,)
                try:
                    self._check_awaitable_ownership(items)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:
                    if drain_on_error:
                        self._raise_with_loop_errors(exc)
                    raise
                runner = self._ensure_runner()
                coro = res if inspect.iscoroutine(res) else _await_any(res)
                try:
                    result = runner.run(coro)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:
                    if drain_on_error:
                        self._raise_with_loop_errors(exc)
                    raise

        if check_loop_error:
            self._check_loop_error()
        return result

    def _prepare(
        self,
        *,
        now_ns: int,
        begin_step: bool,
        calls: list[OpenCall] | None = None,
    ) -> None:
        if begin_step:
            self._recorder.clear_step_events()
        if now_ns > self._now_ns:
            self._now_ns = now_ns
        self._ctx.now_ns = self._now_ns
        if calls is not None:
            self._calls = list(calls)

    def _make_world(
        self, step: int, *, readonly_mode: str | None = None
    ) -> World[Any]:
        return World(
            state=self._state,
            step=step,
            seed=self._seed,
            bug=self._bug,
            now_ns=self._now_ns,
            snapshots=dict(self._snapshots),
            calls=list(self._calls),
            apps=self._apps,
            recorder=self._recorder,
            services=self._services,
            readonly_mode=readonly_mode,
        )

    def _make_readonly_world(self, step: int, mode: str) -> tuple[World[Any], bool]:
        try:
            working = copy.deepcopy(self._state)
            has_copy = True
        except Exception:  # noqa: BLE001
            working = self._state
            has_copy = False
        world = World(
            state=working,
            step=step,
            seed=self._seed,
            bug=self._bug,
            now_ns=self._now_ns,
            snapshots=dict(self._snapshots),
            calls=list(self._calls),
            apps=self._apps,
            recorder=self._recorder,
            services=self._services,
            readonly_mode=mode,
        )
        return world, has_copy

    def _check_recorder_errors(self) -> None:
        defect = self._recorder.take_defect()
        if defect is not None:
            raise HostError.defect(defect)
        err = self._recorder.take_error()
        if err is not None:
            raise TestFailure(err)

    def _settle_hosts(self) -> None:
        errors: list[BaseException] = []
        for host_name, host_impl in self._entries:
            if host_name not in self._apps:
                continue
            app = self._apps[host_name]
            try:
                self._invoke_host_hook(
                    host_impl.settle,
                    app,
                    self._ctx,
                    check_loop_error=False,
                    drain_on_error=False,
                )
            except (HostError, TestFailure, asyncio.CancelledError) as exc:
                errors.append(exc)
            except Exception as exc:  # noqa: BLE001
                wrapped = HostError.no_quiet(str(exc) or type(exc).__name__)
                wrapped.__cause__ = exc
                errors.append(wrapped)
        errors.extend(self._take_loop_errors())
        errors.extend(self._drain_task_errors())
        primary = pick_primary_error(errors)
        if primary is not None:
            raise primary

    def _observe_hosts(self) -> None:
        next_snaps: dict[str, JsonValue] = {}
        errors: list[BaseException] = []
        for host_name, host_impl in self._entries:
            if host_name not in self._apps:
                continue
            try:
                snap = host_impl.observe(self._apps[host_name], self._ctx)
                if snap is not None:
                    try:
                        next_snaps[host_name] = normalize_app_json(snap)
                    except (JsonCodecError, JsonDepthError) as exc:
                        raise HostError.defect(
                            f"observe on host {host_name!r} returned non-JSON: {exc}"
                        ) from exc
            except (Exception, asyncio.CancelledError) as exc:
                errors.append(exc)
        primary = pick_primary_error(errors)
        if primary is not None:
            raise primary
        self._snapshots = next_snaps

    def _snapshot(self) -> JsonValue:
        if len(self._entries) == 1:
            return self._snapshots.get(self._entries[0][0], None)
        return dict(self._snapshots)

    def _check_raised_and_recorded(self, raised: BaseException | None) -> None:
        rec_err = self._recorder.take_error()
        errs: list[BaseException] = []
        if raised is not None:
            errs.append(raised)
        if rec_err is not None:
            errs.append(TestFailure(rec_err))
        primary = pick_primary_error(errs)
        if primary is not None:
            raise primary

    def _run_check(self, step: int) -> None:
        self._recorder.begin_check()
        world, has_copy = self._make_readonly_world(step, "check")
        raised: BaseException | None = None
        try:
            _call_sync_test_hook("check", self._test.check, world)
        except TestFailure as exc:
            raised = exc
        except AssertionError as exc:
            raised = _plain_assertion_failure("check", exc)
        except BaseException as exc:  # noqa: BLE001
            raised = exc
        finally:
            self._recorder.finish()

        defect = self._recorder.take_defect()
        if defect is not None:
            raise HostError.defect(defect)
        if has_copy and not _state_equals(self._state, world._state):
            raise HostError.defect("check is read-only")
        self._check_raised_and_recorded(raised)
        self._check_labels = list(self._recorder.labels)

    def _perform_host_act(self, host_name: str, action: JsonValue) -> JsonValue:
        if host_name not in self._apps:
            raise HostError.defect(f"send names no host {host_name!r}")
        host_impl = self._find_host(host_name)
        raw_reply = self._invoke_host_hook(
            host_impl.act, self._apps[host_name], copy.deepcopy(action), self._ctx
        )
        try:
            return normalize_app_json(raw_reply)
        except (JsonCodecError, JsonDepthError) as exc:
            raise HostError.defect(f"invalid reply from host {host_name!r}: {exc}") from exc

    def _perform_host_round(
        self, host_name: str, actions: list[JsonValue]
    ) -> list[JsonValue]:
        if host_name not in self._apps:
            raise HostError.defect(f"send names no host {host_name!r}")
        host_impl = self._find_host(host_name)
        raw_replies = self._invoke_host_hook(
            host_impl.round, self._apps[host_name], copy.deepcopy(actions), self._ctx
        )
        if not isinstance(raw_replies, list) or len(raw_replies) != len(actions):
            got = len(raw_replies) if isinstance(raw_replies, Sequence) else type(raw_replies).__name__
            raise HostError.defect(
                f"the round returned {got} replies for {len(actions)} actions"
            )
        normalized: list[JsonValue] = []
        for reply in raw_replies:
            try:
                normalized.append(normalize_app_json(reply))
            except (JsonCodecError, JsonDepthError) as exc:
                raise HostError.defect(
                    f"invalid reply from host {host_name!r}: {exc}"
                ) from exc
        return normalized

    def _find_host(self, host_name: str) -> Host[Any, Any, Any, Any]:
        for name, impl in self._entries:
            if name == host_name:
                return impl
        raise HostError.defect(f"send names no host {host_name!r}")

    def choices(
        self, *, calls: list[OpenCall], now_ns: int, step: int, begin_step: bool
    ) -> list[ChoiceWire]:
        self._prepare(now_ns=now_ns, begin_step=begin_step, calls=calls)
        self._recorder.finish()
        world, has_copy = self._make_readonly_world(step, "choices")
        raw_choices = _call_sync_test_hook("choices", self._test.choices, world)
        self._check_recorder_errors()
        if has_copy and not _state_equals(self._state, world._state):
            raise HostError.defect("choices is read-only")
        wire_choices: list[ChoiceWire] = []
        for choice in raw_choices:
            if not isinstance(choice, Choice):
                raise HostError.defect(
                    f"choices must return Choice instances, got {type(choice).__name__}"
                )
            wire_choices.append(choice.to_wire())
        return wire_choices

    def act(
        self, *, action: JsonValue, now_ns: int, step: int, begin_step: bool
    ) -> _ActOutcome:
        self._prepare(now_ns=now_ns, begin_step=begin_step)
        self._recorder.begin_act()
        world = self._make_world(step)
        raised: BaseException | None = None
        try:
            _call_sync_test_hook("act", self._test.act, world, action)
        except TestFailure as exc:
            raised = exc
        except AssertionError as exc:
            raised = _plain_assertion_failure(action_tag(action) or "act", exc)
        except BaseException as exc:  # noqa: BLE001
            raised = exc
        finally:
            self._state = world.state
            self._recorder.finish()

        defect = self._recorder.take_defect()
        if defect is not None:
            raise HostError.defect(defect)
        self._check_raised_and_recorded(raised)

        recorded = list(self._recorder.commands)
        self._recorder.commands.clear()
        _check_command_order(recorded, concurrent=False)

        replies: list[tuple[Sent, JsonValue]] = []
        commands: list[Command] = []
        for item in recorded:
            if isinstance(item, _RecordedSend):
                reply = self._perform_host_act(item.host, item.action)
                replies.append(
                    (
                        Sent(id=item.id, step=step, host=item.host, action=item.action),
                        reply,
                    )
                )
            else:
                commands.append(item.command)

        self._pending_replies.extend(replies)
        result: JsonValue = replies[0][1] if len(replies) == 1 else None
        return _ActOutcome(result=result, commands=commands)

    def round(
        self, *, actions: list[JsonValue], now_ns: int, step: int, begin_step: bool
    ) -> list[_ActOutcome]:
        self._prepare(now_ns=now_ns, begin_step=begin_step)
        self._recorder.begin_act()
        world = self._make_world(step)
        ranges: list[range] = []
        raised: BaseException | None = None
        current_action: JsonValue = None
        try:
            for action in actions:
                current_action = action
                start = len(self._recorder.commands)
                _call_sync_test_hook("act", self._test.act, world, action)
                ranges.append(range(start, len(self._recorder.commands)))
        except TestFailure as exc:
            raised = exc
        except AssertionError as exc:
            raised = _plain_assertion_failure(action_tag(current_action) or "act", exc)
        except BaseException as exc:  # noqa: BLE001
            raised = exc
        finally:
            self._state = world.state
            self._recorder.finish()

        defect = self._recorder.take_defect()
        if defect is not None:
            raise HostError.defect(defect)
        self._check_raised_and_recorded(raised)

        recorded = list(self._recorder.commands)
        self._recorder.commands.clear()
        _check_command_order(recorded, concurrent=True)

        # (act_idx, host_name, action, send_id)
        sends: list[tuple[int, str, JsonValue, str]] = []
        commands: list[Command] = []
        for idx, item in enumerate(recorded):
            if isinstance(item, _RecordedSend):
                act_idx = 0
                for r_idx, rng in enumerate(ranges):
                    if idx in rng:
                        act_idx = r_idx
                        break
                sends.append((act_idx, item.host, item.action, item.id))
            else:
                commands.append(item.command)

        # Group sends per host preserving first-seen host order.
        grouped: dict[str, list[int]] = {}
        for send_idx, (_, host_name, _, _) in enumerate(sends):
            grouped.setdefault(host_name, []).append(send_idx)

        answered: list[tuple[int, int, str, JsonValue, str, JsonValue]] = []
        errors: list[BaseException] = []
        for host_name, send_indices in grouped.items():
            host_actions = [sends[i][2] for i in send_indices]
            try:
                if len(host_actions) > 1:
                    host_replies = self._perform_host_round(host_name, host_actions)
                else:
                    host_replies = [self._perform_host_act(host_name, host_actions[0])]
            except (Exception, asyncio.CancelledError) as exc:
                errors.append(exc)
                continue
            for send_idx, reply in zip(send_indices, host_replies, strict=True):
                act_idx, _, action_val, send_id = sends[send_idx]
                answered.append(
                    (send_idx, act_idx, send_id, action_val, host_name, reply)
                )

        if errors:
            errors.extend(self._take_loop_errors())
            errors.extend(self._drain_task_errors())
            primary = pick_primary_error(errors)
            assert primary is not None
            raise primary

        # Restore original send order.
        answered.sort(key=lambda entry: entry[0])

        counts = [0] * len(actions)
        results: list[JsonValue] = [None] * len(actions)
        for _, act_idx, send_id, action_val, host_name, reply in answered:
            counts[act_idx] += 1
            results[act_idx] = reply
            self._pending_replies.append(
                (
                    Sent(id=send_id, step=step, host=host_name, action=action_val),
                    reply,
                )
            )

        outcomes: list[_ActOutcome] = []
        for idx, res in enumerate(results):
            outcomes.append(
                _ActOutcome(
                    result=res if counts[idx] == 1 else None,
                    commands=[],
                )
            )
        if outcomes:
            outcomes[0].commands = commands
        return outcomes

    def turn(self, *, now_ns: int, step: int) -> None:
        self._prepare(now_ns=now_ns, begin_step=False)
        self._recorder.finish()
        self._settle_hosts()

    def settle(self, *, now_ns: int, step: int) -> JsonValue:
        self._prepare(now_ns=now_ns, begin_step=False)
        self._recorder.finish()
        self._settle_hosts()
        self._observe_hosts()
        return self._snapshot()

    def reply(self, *, calls: list[OpenCall], now_ns: int, step: int) -> None:
        self._prepare(now_ns=now_ns, begin_step=False, calls=calls)
        self._recorder.finish()
        pending = list(self._pending_replies)
        self._pending_replies.clear()
        errors: list[BaseException] = []
        for sent, reply_val in pending:
            world = self._make_world(step)
            raised: BaseException | None = None
            try:
                _call_sync_test_hook(
                    "reply", self._test.reply, world, sent, reply_val
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except TestFailure as exc:
                wrapped = _wrap_reply_failure(exc, sent)
                wrapped.__cause__ = exc
                raised = wrapped
            except AssertionError as exc:
                tag = action_tag(sent.action) or sent.host or "reply"
                plain = _plain_assertion_failure(tag, exc)
                wrapped = _wrap_reply_failure(plain, sent)
                wrapped.__cause__ = exc
                raised = wrapped
            except BaseException as exc:  # noqa: BLE001
                raised = exc
            finally:
                self._state = world.state

            defect = self._recorder.take_defect()
            rec_err = self._recorder.take_error()
            if defect is not None:
                err_defect = HostError.defect(defect)
                if raised is not None:
                    err_defect.__cause__ = raised
                errors.append(err_defect)
                break
            if raised is not None:
                errors.append(raised)
            if rec_err is not None:
                errors.append(TestFailure(rec_err))
            if any(not is_masked_error(err) for err in errors):
                break

        primary = pick_primary_error(errors)
        if primary is not None:
            raise primary

    def check(self, *, calls: list[OpenCall], now_ns: int, step: int) -> None:
        self._prepare(now_ns=now_ns, begin_step=False, calls=calls)
        self._recorder.finish()
        self._run_check(step)

    def last_check_labels(self) -> list[Label]:
        return list(self._check_labels)

    def take_events(self) -> list[HostEvent]:
        return self._recorder.take_events()

    def encode_state(self) -> JsonValue | UnsetType:
        if not self._has_state_override and self._state is None:
            return UNSET
        try:
            return normalize_app_json(self._state)
        except (JsonCodecError, JsonDepthError) as exc:
            raise TestFailure.assert_("state", str(exc)) from exc

    def next_timer_ns(self) -> int | None:
        earliest: int | None = None
        for host_name, host_impl in self._entries:
            if host_name not in self._apps:
                continue
            timer = host_impl.next_timer_ns(self._apps[host_name])
            if timer is not None and (earliest is None or timer < earliest):
                earliest = timer
        return earliest

    def _close_collect(self) -> list[BaseException]:
        errors: list[BaseException] = []
        try:
            for host_name, host_impl in reversed(self._entries):
                if host_name not in self._apps:
                    continue
                app = self._apps.pop(host_name)
                try:
                    self._invoke_host_hook(
                        host_impl.close,
                        app,
                        self._ctx,
                        check_loop_error=False,
                        drain_on_error=False,
                    )
                except (Exception, asyncio.CancelledError) as exc:
                    errors.append(exc)
        finally:
            errors.extend(self._take_loop_errors())
            errors.extend(self._drain_task_errors())
            if self._runner is not None:
                runner = self._runner
                self._runner = None
                try:
                    runner.close()
                except (Exception, asyncio.CancelledError) as exc:
                    errors.append(exc)
                errors.extend(self._take_loop_errors())
        return errors

    def close(self, *, raise_error: bool = False) -> None:
        errors = self._close_collect()
        if raise_error:
            primary = pick_primary_error(errors)
            if primary is not None:
                raise primary


@dataclass(slots=True)
class _Session:
    test_index: int
    node: str
    now_ns: int
    trial: _Trial
    step: int = 0
    step_open: bool = False
    round: list[_QueuedAct] = field(default_factory=list)
    round_expected: int = 0
    round_schedule: Schedule | None = None

    def begin_step(self) -> tuple[int, bool]:
        opened = not self.step_open
        if opened:
            self.step += 1
        self.step_open = False
        return self.step, opened

    def begin_choices(self) -> tuple[int, bool]:
        opened = not self.step_open
        if opened:
            self.step += 1
        self.step_open = True
        return self.step, opened

    def discard_round(self) -> None:
        self.round.clear()
        self.round_expected = 0
        self.round_schedule = None

    def incomplete_round(self, op: str) -> str | None:
        if not self.round:
            return None
        expected = self.round_expected
        got = len(self.round)
        self.discard_round()
        return f"a round of {expected} acts got only {got} before {op}"


def _prepare_tests(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
) -> tuple[list[Test[Any, Any]], list[TestInfo]]:
    test_list = [tests] if isinstance(tests, Test) else list(tests)
    if not test_list:
        raise ValueError("serve_tests needs at least one test")

    seen_ids: set[str] = set()
    infos: list[TestInfo] = []
    for idx, test in enumerate(test_list):
        if not isinstance(test, Test):
            raise TypeError(f"test {idx} must be a Test instance, got {type(test).__name__}")
        for hook_name in ("info", "hosts"):
            if inspect.iscoroutinefunction(getattr(test, hook_name, None)):
                raise ValueError(
                    f"test {idx}: Test.{hook_name} must be synchronous (async def is not supported)"
                )
        raw_info = test.info()
        for hook_name in ("state", "choices", "act", "reply", "check"):
            if inspect.iscoroutinefunction(getattr(test, hook_name, None)):
                raise ValueError(
                    f"test {raw_info.id!r}: Test.{hook_name} must be synchronous "
                    f"(async def is not supported)"
                )
        declared_hosts = test.hosts()
        if not declared_hosts:
            raise ValueError(f"test {raw_info.id!r}: hosts must not be empty")
        host_names = list(declared_hosts.keys())

        info = TestInfo(
            id=raw_info.id,
            hosts=host_names,
            description=raw_info.description,
            max_steps=raw_info.max_steps,
            bug=raw_info.bug,
            services=list(raw_info.services) if raw_info.services is not None else None,
            concurrency=raw_info.concurrency,
            allow_pending=raw_info.allow_pending,
            processes=raw_info.processes,
            cover=list(raw_info.cover) if raw_info.cover is not None else None,
        )

        if not isinstance(info.id, str) or not info.id:
            raise ValueError(f"test {idx} has an empty id")
        if info.id in seen_ids:
            raise ValueError(f"test id {info.id!r} is given twice")
        seen_ids.add(info.id)

        if info.max_steps is not None and (
            isinstance(info.max_steps, bool)
            or not isinstance(info.max_steps, int)
            or info.max_steps < 1
        ):
            raise ValueError(f"test {info.id!r}: max_steps must be at least 1")
        if info.bug is not None and (not isinstance(info.bug, str) or not info.bug):
            raise ValueError(f"test {info.id!r}: bug must not be empty")
        if info.services is not None and any(
            not isinstance(s, str) or not s for s in info.services
        ):
            raise ValueError(f"test {info.id!r}: a service name must not be empty")
        if any(not isinstance(h, str) or not h for h in info.hosts):
            raise ValueError(f"test {info.id!r}: a host name must not be empty")
        if len(set(info.hosts)) != len(info.hosts):
            raise ValueError(f"test {info.id!r}: a host name is given twice")
        if info.concurrency is not None and (
            isinstance(info.concurrency, bool)
            or not isinstance(info.concurrency, int)
            or info.concurrency < 2
        ):
            raise ValueError(
                f"test {info.id!r}: concurrency must be at least 2 when set"
            )
        if info.processes is not None and (
            isinstance(info.processes, bool)
            or not isinstance(info.processes, int)
            or info.processes < 1
        ):
            raise ValueError(f"test {info.id!r}: processes must be at least 1 when set")
        if info.cover is not None:
            try:
                check_cover(info.cover)
            except ProtocolError as exc:
                raise ValueError(f"test {info.id!r}: {exc}") from exc

        try:
            encode_test_info(info)
        except ProtocolError as exc:
            raise ValueError(f"test {info.id!r}: {exc}") from exc

        infos.append(info)

    return test_list, infos


def _write_reply(
    duplex: Duplex, reply: Reply, *, chunked: bool, limits: Limits
) -> None:
    if duplex.description != "stdio":
        _flush_stdio()
    try:
        line = encode_reply(reply)
        if chunked and len(line) > limits.max_frame_bytes:
            chunks = encode_chunked_frame(line, reply.id, limits)
            for chunk in chunks:
                duplex.write(chunk)
        else:
            duplex.write(line)
        duplex.flush()
    except ProtocolError as exc:
        fallback = Reply.failed(
            reply.id,
            ReplyError(
                kind=ErrorKind.PROTOCOL,
                message=f"failed to encode reply: {exc}",
            ),
        )
        fallback_line = encode_reply(fallback)
        duplex.write(fallback_line)
        duplex.flush()


def _reply_is_masked(reply: Reply) -> bool:
    return (
        reply.error is not None
        and reply.error.kind is ErrorKind.ASSERT
        and reply.error.failure is not None
        and reply.error.failure.known_bug
    )


def _finish_reply(
    trial: _Trial,
    node: str,
    now_ns: int,
    reply: Reply,
    *,
    include_state: bool = True,
    include_events: bool = True,
) -> Reply:
    if include_events:
        raw_events = trial.take_events()
        reply.events = [
            Event(
                node=node,
                name=ev.name,
                t_ns=now_ns,
                data=UNSET if ev.data is None else ev.data,
            )
            for ev in raw_events
        ]
    if include_state:
        try:
            reply.state = trial.encode_state()
        except (Exception, asyncio.CancelledError) as exc:
            if reply.ok or (_reply_is_masked(reply) and not is_masked_error(exc)):
                prev_events = reply.events
                reply = Reply.failed(reply.id, _map_exception(exc))
                reply.events = prev_events
    try:
        next_timer = trial.next_timer_ns()
    except (Exception, asyncio.CancelledError) as exc:
        if reply.ok or (_reply_is_masked(reply) and not is_masked_error(exc)):
            prev_events = reply.events
            prev_state = reply.state
            reply = Reply.failed(reply.id, _map_exception(exc))
            reply.events = prev_events
            reply.state = prev_state
        next_timer = None
    if reply.next_timer_ns is None:
        reply.next_timer_ns = next_timer
    reply.timers = {node: reply.next_timer_ns}
    return reply


def _flush_round(
    session: _Session,
    duplex: Duplex,
    *,
    chunked: bool,
    limits: Limits,
) -> None:
    if not session.round:
        return
    acts = list(session.round)
    session.discard_round()
    max_now = max(act.now_ns for act in acts)
    if max_now > session.now_ns:
        session.now_ns = max_now
    step, begin_step = session.begin_step()
    actions = [act.action for act in acts]
    try:
        outcomes = session.trial.round(
            actions=actions,
            now_ns=session.now_ns,
            step=step,
            begin_step=begin_step,
        )
    except (Exception, asyncio.CancelledError) as exc:
        err = _map_exception(exc)
        for i, act in enumerate(acts):
            reply = _finish_reply(
                session.trial,
                session.node,
                session.now_ns,
                Reply.failed(act.id, err),
                include_state=True,
                include_events=(i == 0),
            )
            _write_reply(duplex, reply, chunked=chunked, limits=limits)
        return

    if len(outcomes) != len(acts):
        msg = f"the round returned {len(outcomes)} replies for {len(acts)} actions"
        for i, act in enumerate(acts):
            reply = _finish_reply(
                session.trial,
                session.node,
                session.now_ns,
                Reply.failed(act.id, ReplyError(kind=ErrorKind.DEFECT, message=msg)),
                include_state=True,
                include_events=(i == 0),
            )
            _write_reply(duplex, reply, chunked=chunked, limits=limits)
        return

    for i, (act, outcome) in enumerate(zip(acts, outcomes, strict=True)):
        r = Reply.with_result(act.id, outcome.result)
        if i == 0:
            r.commands = outcome.commands
        reply = _finish_reply(
            session.trial,
            session.node,
            session.now_ns,
            r,
            include_state=True,
            include_events=(i == 0),
        )
        _write_reply(duplex, reply, chunked=chunked, limits=limits)


def serve_tests_on(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    duplex: Duplex,
    *,
    chunked: bool = True,
    limits: Limits | None = None,
) -> None:
    """Serve `tests` over `duplex` using host protocol v4 until EOF."""
    test_list, infos = _prepare_tests(tests)
    lim = limits if limits is not None else Limits()
    reassembler = FrameReassembler(limits=lim)
    session: _Session | None = None

    def _find_test(test_id: str) -> int | None:
        for idx, info in enumerate(infos):
            if info.id == test_id:
                return idx
        return None

    try:
        while True:
            try:
                raw_line = duplex.read_line()
            except FrameTooLargeError as exc:
                raise ProtocolError.frame_too_large(
                    exc.limit + 1, exc.limit
                ) from exc

            if raw_line is None:
                if session is not None:
                    session.discard_round()
                    session.trial.close()
                    session = None
                reassembler.check_eof()
                return

            frame = reassembler.push_line(raw_line)
            if frame is None:
                continue

            try:
                req_id, req = decode_reassembled_request(frame, lim)
            except ProtocolError as err:
                if err.kind is ProtocolErrorKind.MALFORMED:
                    maybe_id = extract_reply_id(frame)
                    if maybe_id is not None:
                        _write_reply(
                            duplex,
                            Reply.failed(
                                maybe_id,
                                ReplyError(kind=ErrorKind.PROTOCOL, message=str(err)),
                            ),
                            chunked=chunked,
                            limits=lim,
                        )
                raise

            if isinstance(req, DescribeRequest):
                result = encode_describe_result(DescribeResult(tests=infos))
                _write_reply(
                    duplex,
                    Reply.with_result(req_id, result),
                    chunked=chunked,
                    limits=lim,
                )
                continue

            if isinstance(req, OpenRequest):
                if session is not None:
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.PROTOCOL,
                                message="the trial is already open",
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue
                if len(req.nodes) != 1:
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.UNKNOWN_NODE,
                                message=(
                                    f"a single-node host holds one node, "
                                    f"but open names {len(req.nodes)}"
                                ),
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue
                node = req.nodes[0]
                if req.test is not None:
                    idx = _find_test(req.test)
                    if idx is None:
                        names = ", ".join(info.id for info in infos)
                        _write_reply(
                            duplex,
                            Reply.failed(
                                req_id,
                                ReplyError(
                                    kind=ErrorKind.PROTOCOL,
                                    message=f"no test named '{req.test}' (this host serves: {names})",
                                ),
                            ),
                            chunked=chunked,
                            limits=lim,
                        )
                        continue
                elif len(infos) == 1:
                    idx = 0
                else:
                    names = ", ".join(info.id for info in infos)
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.PROTOCOL,
                                message=(
                                    f"the host serves {len(infos)} tests: "
                                    f"open must name one with 'test' ({names})"
                                ),
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue

                try:
                    trial = _Trial(test_list[idx], infos[idx], req)
                except (Exception, asyncio.CancelledError) as exc:
                    _write_reply(
                        duplex,
                        Reply.failed(req_id, _map_exception(exc)),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue

                reply = _finish_reply(
                    trial,
                    node,
                    req.now_ns,
                    Reply.quiet(req_id),
                    include_state=True,
                    include_events=True,
                )
                if reply.ok:
                    reply.labels = trial.last_check_labels()
                    session = _Session(
                        test_index=idx,
                        node=node,
                        now_ns=req.now_ns,
                        trial=trial,
                    )
                else:
                    trial.close()
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if session is None:
                _write_reply(
                    duplex,
                    Reply.failed(
                        req_id,
                        ReplyError(
                            kind=ErrorKind.NOT_OPEN,
                            message=f"a trial starts with 'open' (got {req.op} id {req_id})",
                        ),
                    ),
                    chunked=chunked,
                    limits=lim,
                )
                continue

            req_node: str | None = getattr(req, "node", None)
            if req_node is not None and req_node != session.node:
                _write_reply(
                    duplex,
                    Reply.failed(
                        req_id,
                        ReplyError(
                            kind=ErrorKind.UNKNOWN_NODE,
                            message=(
                                f"no node '{req_node}' on this host "
                                f"(it holds '{session.node}')"
                            ),
                        ),
                    ),
                    chunked=chunked,
                    limits=lim,
                )
                continue

            if isinstance(req, ActRequest):
                runtime_sched = req.schedules.runtime
                calls = (
                    runtime_sched.calls
                    if (runtime_sched is not None and runtime_sched.calls is not None)
                    else 1
                )
                info = infos[session.test_index]
                concurrency = info.concurrency or 0
                if calls > 1 and concurrency < 2:
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.PROTOCOL,
                                message="host doesn't support concurrent rounds",
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue
                if calls > 1 and calls > concurrency:
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.PROTOCOL,
                                message=(
                                    f"a round of {calls} acts exceeds test "
                                    f"{info.id!r}'s concurrency: {concurrency}"
                                ),
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue

                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns

                if calls > 1 or session.round:
                    if not session.round:
                        session.round_expected = max(calls, 1)
                        session.round_schedule = runtime_sched
                    session.round.append(
                        _QueuedAct(id=req_id, action=req.action, now_ns=req.now_ns)
                    )
                    if len(session.round) >= session.round_expected:
                        _flush_round(session, duplex, chunked=chunked, limits=lim)
                else:
                    step, begin_step = session.begin_step()
                    try:
                        outcome = session.trial.act(
                            action=req.action,
                            now_ns=session.now_ns,
                            step=step,
                            begin_step=begin_step,
                        )
                        r = Reply.with_result(req_id, outcome.result)
                        r.commands = outcome.commands
                    except (Exception, asyncio.CancelledError) as exc:
                        r = Reply.failed(req_id, _map_exception(exc))
                    reply = _finish_reply(
                        session.trial,
                        session.node,
                        session.now_ns,
                        r,
                        include_state=True,
                        include_events=True,
                    )
                    _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, CloseRequest):
                closing = session
                session = None
                incomplete = closing.incomplete_round("close")
                if incomplete is not None:
                    closing.trial.close()
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(kind=ErrorKind.PROTOCOL, message=incomplete),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue
                try:
                    closing.trial.close(raise_error=True)
                    r = Reply.quiet(req_id)
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    closing.trial,
                    closing.node,
                    closing.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            incomplete = session.incomplete_round(req.op)
            if incomplete is not None:
                _write_reply(
                    duplex,
                    Reply.failed(
                        req_id,
                        ReplyError(kind=ErrorKind.PROTOCOL, message=incomplete),
                    ),
                    chunked=chunked,
                    limits=lim,
                )
                continue

            if isinstance(req, TurnRequest):
                if req.deliver is not UNSET or not req.timers:
                    _write_reply(
                        duplex,
                        Reply.failed(
                            req_id,
                            ReplyError(
                                kind=ErrorKind.PROTOCOL,
                                message="a single-node host does not handle deliver turns",
                            ),
                        ),
                        chunked=chunked,
                        limits=lim,
                    )
                    continue
                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns
                try:
                    session.trial.turn(now_ns=session.now_ns, step=session.step)
                    r = Reply.quiet(req_id)
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    session.trial,
                    session.node,
                    session.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, SettleRequest):
                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns
                try:
                    snapshot = session.trial.settle(
                        now_ns=session.now_ns, step=session.step
                    )
                    r = Reply.with_result(req_id, snapshot)
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    session.trial,
                    session.node,
                    session.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, ChoicesRequest):
                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns
                step, begin_step = session.begin_choices()
                try:
                    choices = session.trial.choices(
                        calls=req.calls,
                        now_ns=session.now_ns,
                        step=step,
                        begin_step=begin_step,
                    )
                    r = Reply.with_result(
                        req_id,
                        encode_choices_result(ChoicesResult(choices=choices)),
                    )
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    session.trial,
                    session.node,
                    session.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, ReplyRequest):
                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns
                try:
                    session.trial.reply(
                        calls=req.calls, now_ns=session.now_ns, step=session.step
                    )
                    r = Reply.quiet(req_id)
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    session.trial,
                    session.node,
                    session.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, CheckRequest):
                if req.now_ns > session.now_ns:
                    session.now_ns = req.now_ns
                try:
                    session.trial.check(
                        calls=req.calls, now_ns=session.now_ns, step=session.step
                    )
                    r = Reply.quiet(req_id)
                except (Exception, asyncio.CancelledError) as exc:
                    r = Reply.failed(req_id, _map_exception(exc))
                reply = _finish_reply(
                    session.trial,
                    session.node,
                    session.now_ns,
                    r,
                    include_state=True,
                    include_events=True,
                )
                if reply.ok:
                    reply.labels = session.trial.last_check_labels()
                _write_reply(duplex, reply, chunked=chunked, limits=lim)
                continue

            if isinstance(req, EvictRequest):
                _write_reply(
                    duplex,
                    Reply.failed(
                        req_id,
                        ReplyError(
                            kind=ErrorKind.PROTOCOL,
                            message="a single-node host's node isn't evicted",
                        ),
                    ),
                    chunked=chunked,
                    limits=lim,
                )
                continue
    finally:
        if session is not None:
            session.discard_round()
            session.trial.close()


def serve_tests_streams(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    input_stream: BinaryIO,
    output_stream: BinaryIO,
    *,
    chunked: bool = True,
    limits: Limits | None = None,
) -> None:
    """Serve `tests` over arbitrary binary input/output streams (handy for in-memory tests)."""
    lim = limits if limits is not None else Limits()
    duplex = StreamDuplex(
        input_stream,
        output_stream,
        description="streams",
        max_frame_bytes=lim.max_frame_bytes,
        close_streams=False,
    )
    serve_tests_on(tests, duplex, chunked=chunked, limits=lim)


def serve_tests(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    *,
    limits: Limits | None = None,
) -> None:
    """Serve `tests` over the protocol channel selected by tear's environment variables."""
    _prepare_tests(tests)
    lim = limits if limits is not None else Limits()
    with open_transport(max_frame_bytes=lim.max_frame_bytes) as duplex:
        if duplex.description != "stdio":
            _configure_line_buffering()
        serve_tests_on(tests, duplex, chunked=True, limits=lim)


def dial(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    target: str,
    *,
    name: str = "main",
    token: str | None = None,
    limits: Limits | None = None,
) -> None:
    """Dial tear at loopback TCP or Unix socket `target`, send Hello, and serve `tests`."""
    _prepare_tests(tests)
    lim = limits if limits is not None else Limits()
    resolved_token = token
    if resolved_token is None:
        env_token = os.environ.pop("TEAR_SOCKET_TOKEN", None)
        resolved_token = env_token if env_token else None
    elif resolved_token == "":
        resolved_token = None
    with dial_transport(
        target,
        host_name=name,
        token=resolved_token,
        send_hello=True,
        max_frame_bytes=lim.max_frame_bytes,
    ) as duplex:
        _configure_line_buffering()
        serve_tests_on(tests, duplex, chunked=True, limits=lim)


__all__ = [
    "dial",
    "serve_tests",
    "serve_tests_on",
    "serve_tests_streams",
]
