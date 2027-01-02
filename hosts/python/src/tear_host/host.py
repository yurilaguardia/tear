"""Local host abstraction, deterministic PRNG, and threaded/asyncio round helpers."""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Awaitable, Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar, cast

_MASK64 = (1 << 64) - 1

AppT = TypeVar("AppT")
ActionT = TypeVar("ActionT")
ReplyT = TypeVar("ReplyT")
SnapT = TypeVar("SnapT")


class HostRng:
    """Deterministic SplitMix64 PRNG matching Rust `tear_host::HostRng`."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state: int = int(seed) & _MASK64

    def next_u64(self) -> int:
        """Advance state and return the next unsigned 64-bit integer."""
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def next_range(self, upper: int) -> int:
        """Return a uniformly distributed integer in `[0, upper)` (or 0 if `upper <= 1`)."""
        if upper <= 1:
            return 0
        if upper > _MASK64:
            raise ValueError(f"upper must fit in u64, got {upper}")
        threshold = ((-upper) & _MASK64) % upper
        while True:
            x = self.next_u64()
            if x >= threshold:
                return x % upper


@dataclass(slots=True)
class HostCtx:
    """Trial context handed to a local host's lifecycle hooks."""

    seed: int
    now_ns: int
    bug: str | None = None
    services: dict[str, str] = field(default_factory=dict)
    data_dir: str = ""
    shared_dir: str | None = None
    record_dir: str | None = None

    @property
    def urls(self) -> dict[str, str]:
        """Stand-in service URLs by name (alias for `services`)."""
        return self.services


def threaded_round(
    app: AppT,
    actions: Sequence[ActionT],
    fn: Callable[[AppT, ActionT], ReplyT],
    *,
    barrier: bool = True,
) -> list[ReplyT]:
    """Run `fn(app, action)` concurrently across OS threads and return replies in order.

    When `len(actions) > 1` and `barrier=True`, all worker threads synchronize on a
    `threading.Barrier` before invoking `fn` so concurrent operations genuinely race.
    All threads are joined before re-raising the first exception (in action order).
    """
    count = len(actions)
    if count == 0:
        return []
    if count == 1:
        return [fn(app, actions[0])]

    start_barrier = threading.Barrier(count) if barrier else None
    results: list[ReplyT | None] = [None] * count
    errors: list[BaseException | None] = [None] * count

    def _worker(index: int, action: ActionT) -> None:
        try:
            if start_barrier is not None:
                start_barrier.wait()
            results[index] = fn(app, action)
        except BaseException as exc:  # noqa: BLE001
            errors[index] = exc

    threads: list[threading.Thread] = [
        threading.Thread(target=_worker, args=(idx, action), daemon=True)
        for idx, action in enumerate(actions)
    ]
    started: list[threading.Thread] = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
    except BaseException:
        if start_barrier is not None:
            start_barrier.abort()
        for thread in started:
            thread.join()
        raise

    for thread in started:
        thread.join()

    for err in errors:
        if err is not None:
            raise err

    return cast(list[ReplyT], results)


async def async_round(
    app: AppT,
    actions: Sequence[ActionT],
    fn: Callable[[AppT, ActionT], Awaitable[ReplyT] | ReplyT],
) -> list[ReplyT]:
    """Launch each `fn(app, action)` as an `asyncio.Task` on the trial loop and gather replies in order."""
    if not actions:
        return []

    async def _run_one(action: ActionT) -> ReplyT:
        res = fn(app, action)
        if inspect.isawaitable(res):
            return await res
        return res

    tasks: list[asyncio.Task[ReplyT]] = [
        asyncio.create_task(_run_one(action)) for action in actions
    ]
    settled = await asyncio.gather(*tasks, return_exceptions=True)
    for item in settled:
        if isinstance(item, BaseException):
            raise item
    return cast(list[ReplyT], list(settled))


async def _gather_started_async_round(
    first_awaitable: Awaitable[ReplyT],
    app: AppT,
    rest: Sequence[ActionT],
    act_fn: Callable[[AppT, ActionT], ReplyT | Awaitable[ReplyT]],
) -> list[ReplyT]:
    async def _await_first() -> ReplyT:
        return await first_awaitable

    async def _run_rest(action: ActionT) -> ReplyT:
        res = act_fn(app, action)
        if inspect.isawaitable(res):
            return await res
        return res

    tasks: list[asyncio.Task[ReplyT]] = [asyncio.create_task(_await_first())]
    for action in rest:
        tasks.append(asyncio.create_task(_run_rest(action)))
    settled = await asyncio.gather(*tasks, return_exceptions=True)
    for item in settled:
        if isinstance(item, BaseException):
            raise item
    return cast(list[ReplyT], list(settled))


class _StartedAsyncRound(Generic[AppT, ActionT, ReplyT]):
    """Awaitable returned by `Host.round` when a synchronous `act` returns an awaitable."""

    __slots__ = ("prefix", "first", "app", "rest", "act_fn")

    def __init__(
        self,
        prefix: list[ReplyT],
        first: Awaitable[ReplyT],
        app: AppT,
        rest: Sequence[ActionT],
        act_fn: Callable[[AppT, ActionT], ReplyT | Awaitable[ReplyT]],
    ) -> None:
        self.prefix = prefix
        self.first = first
        self.app = app
        self.rest = rest
        self.act_fn = act_fn

    def __await__(self) -> Generator[Any, None, list[ReplyT]]:
        if self.prefix:
            return _finish_mixed_async_round(
                self.prefix, self.first, self.app, self.rest, self.act_fn
            ).__await__()
        return _gather_started_async_round(
            self.first, self.app, self.rest, self.act_fn
        ).__await__()


class Host(Generic[AppT, ActionT, ReplyT, SnapT]):
    """A local host wrapping one real app started fresh for each trial.

    Event-loop ownership:
    - Hooks declared as `async def` run on the trial's persistent `asyncio.Runner` event
      loop, so `asyncio.get_running_loop()`, `asyncio.create_task()`, and
      `asyncio.gather()` work directly inside them.
    - Plain synchronous `def` hooks run outside any running event loop, so synchronous
      code calling `asyncio.run(...)` works normally. If a plain `def` hook returns a
      coroutine or other awaitable, tear awaits it on the trial's event loop. Hooks that
      call `asyncio.get_running_loop()`, `asyncio.create_task()`, or `asyncio.gather()`
      must be declared `async def`.
    """

    def open(self, ctx: HostCtx) -> AppT | Awaitable[AppT]:
        """Start a fresh app instance for the trial."""
        raise NotImplementedError

    def act(
        self, app: AppT, action: ActionT, ctx: HostCtx
    ) -> ReplyT | Awaitable[ReplyT]:
        """Apply one action to `app` and return its JSON-serializable reply."""
        raise NotImplementedError

    def round(
        self, app: AppT, actions: list[ActionT], ctx: HostCtx
    ) -> list[ReplyT] | Awaitable[list[ReplyT]]:
        """Apply a concurrent round of actions, returning one reply per action in order.

        If `act` is an `async def` coroutine function (or a plain `def` returning an
        awaitable), all actions in the round are launched concurrently via `async_round`.
        Otherwise they run sequentially outside any event loop; synchronous apps opt into
        OS-thread concurrency via `threaded_round`.
        """
        if not actions:
            return []
        if inspect.iscoroutinefunction(self.act):
            return async_round(app, actions, lambda a, act: self.act(a, act, ctx))

        first = self.act(app, actions[0], ctx)
        if inspect.isawaitable(first):
            return _StartedAsyncRound(
                [], first, app, actions[1:], lambda a, act: self.act(a, act, ctx)
            )

        replies: list[ReplyT] = [first]
        for action in actions[1:]:
            res = self.act(app, action, ctx)
            if inspect.isawaitable(res):
                # Mixed sync/async return from act: finish remaining on the event loop.
                return _StartedAsyncRound(
                    replies,
                    res,
                    app,
                    actions[len(replies) + 1 :],
                    lambda a, act: self.act(a, act, ctx),
                )
            replies.append(res)
        return replies

    def observe(self, app: AppT, ctx: HostCtx) -> SnapT | None:
        """Read-only snapshot at quiet, or None when the host has none."""
        return None

    def settle(self, app: AppT, ctx: HostCtx) -> None | Awaitable[None]:
        """Await any background work before the app counts as quiet."""
        return None

    def next_timer_ns(self, app: AppT) -> int | None:
        """Earliest pending virtual timer on this host (Unix-epoch nanoseconds), if any."""
        return None

    def close(self, app: AppT, ctx: HostCtx) -> None | Awaitable[None]:
        """Clean up resources at the end of a trial."""
        return None


async def _finish_mixed_async_round(
    prefix: list[ReplyT],
    current_awaitable: Awaitable[ReplyT],
    app: AppT,
    rest: Sequence[ActionT],
    act_fn: Callable[[AppT, ActionT], ReplyT | Awaitable[ReplyT]],
) -> list[ReplyT]:
    tail = await _gather_started_async_round(current_awaitable, app, rest, act_fn)
    return prefix + tail


__all__ = [
    "ActionT",
    "AppT",
    "Host",
    "HostCtx",
    "HostRng",
    "ReplyT",
    "SnapT",
    "async_round",
    "threaded_round",
]
