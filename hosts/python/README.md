# tear-host (Python)

Python host helper for [tear](../../README.md) model-based testing over host protocol v4.

`tear_host` has zero third-party runtime dependencies (Python 3.11+ standard library only) and supports synchronous, multithreaded, and `asyncio` applications.

## Quick start

Define a `Host` for your real application, a `Test` that lists choices, sends actions, and checks invariants, and serve it with `serve_tests`:

```python
from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, g, serve_tests


class CounterApp:
    def __init__(self, bug: str | None) -> None:
        self.bug = bug
        self.total = 0

    def add(self, n: int) -> int:
        if self.bug == "overflow" and self.total + n > 10:
            self.total = 0
        else:
            self.total += n
        return self.total


class CounterHost(Host[CounterApp, dict[str, int], int, int]):
    def open(self, ctx: HostCtx) -> CounterApp:
        return CounterApp(ctx.bug)

    def act(self, app: CounterApp, action: dict[str, int], ctx: HostCtx) -> int:
        return app.add(action["n"])

    def observe(self, app: CounterApp, ctx: HostCtx) -> int:
        return app.total


class CounterTest(Test[int, dict[str, int]]):
    def info(self) -> TestInfo:
        return TestInfo(id="counter", hosts=["app"], bug="overflow", max_steps=20)

    def hosts(self) -> dict[str, Host[CounterApp, dict[str, int], int, int]]:
        return {"app": CounterHost()}

    def state(self) -> int:
        return 0

    def choices(self, w: World[int]) -> list[Choice[dict[str, int]]]:
        return [Choice.generated("add", g.object({"n": g.int(1, 5)}))]

    def act(self, w: World[int], action: dict[str, int]) -> None:
        w.state += action["n"]
        w.send("app", action)

    def check(self, w: World[int]) -> None:
        expect_eq("total-agrees", w.app("app").total, w.state)


if __name__ == "__main__":
    serve_tests(CounterTest())
```

Save it as `counter.tear.py` and run it with `tear test` (or pass the folder containing it):

```sh
tear test counter.tear.py --plant-bug
tear test counter.tear.py --fixed
```

## Concurrent rounds

Set `concurrency >= 2` on `TestInfo` to let `tear test --concurrency` submit multiple actions in one step:

- **`asyncio` hosts**: Implement `async def open / act / settle / close` on `Host`. Each trial runs `async def` hooks on a single persistent `asyncio.Runner` (closed on `close`), and `Host.round` automatically launches all actions in a round concurrently with `async_round` (`asyncio.create_task` + `asyncio.gather`). Plain synchronous `def` hooks are always called outside any event loop (for both single actions and concurrent rounds), so synchronous wrappers calling `asyncio.run(...)` work normally; they may return plain values, lazy coroutines/awaitables, or `asyncio.Future` instances already attached to the trial's own event loop (if created by an `async def` hook). Declare hooks as `async def` as the portable way to call `asyncio.get_running_loop()`, `asyncio.create_task()`, or `asyncio.gather()` (sync `def` hooks have no running loop, though `asyncio.gather()` can behave differently across Python versions when an earlier `async def` hook already created the trial loop). Note also that Python prints one-time warnings (such as `DeprecationWarning` or an unawaited-coroutine `RuntimeWarning` on an invalid sync hook) only once per process, so `--twice` output comparisons can differ on wrongly written hooks.
- **Multithreaded hosts**: Override `Host.round` and call `threaded_round(app, actions, fn, barrier=True)` to run each action on its own OS thread synchronized at a `threading.Barrier` so lock-free check-then-act races surface reliably.

## Limits & notes

- **Synchronous local-host steps**: This helper runs each local-host step synchronously and does not emit `pending: true` replies (`allow_pending` is accepted on the wire codec only). When driving stand-in external services, start background work inside `Host.act` and return, then answer open service calls in a subsequent step.
- **Default `Host.round` for synchronous hosts**: When `Host.act` is synchronous, the default `Host.round` runs the round's actions sequentially in order (matching Rust `tear-host`). Multithreaded apps using `concurrency >= 2` must override `Host.round` with `threaded_round`.
- **Background tasks**: Unfinished `asyncio` tasks are not awaited automatically at step boundaries—implement `Host.settle` to wait for background work before the host reports quiet. Uncaught exceptions in event-loop callbacks and completed tasks on the trial event loop (whether detached or retained by the app) are captured and fail the trial unless their exception was explicitly retrieved.
- **Real time and OS threads**: Real wall-clock `asyncio.sleep(t > 0)` timers and OS thread interleaving order are outside the local host helper's determinism guarantees.
- **Plain `assert` identities without debug ranges**: Plain `assert` failures include source column offsets so two assertions on the same line stay distinct during shrinking. Running Python with `PYTHONNODEBUGRANGES=1` strips column ranges, so two plain `assert` statements on one line share one identity; use named `expect_eq` / `assert_that` checks when debug ranges are disabled.
- **Read-only `check`/`choices` state**: Read-only hooks receive a `copy.deepcopy` snapshot of `world.state` (preserving exact built-in container types) and compare before/after by net equality for in-place mutations—so writing a Python-equal value such as `True` over `1` inside `check` is not trapped as a write, while the live trial state remains untouched. Custom state objects that cannot be deep-copied cannot be checked for in-place mutations; direct `world.state = ...` assignment is still rejected.
- **`next_timer_ns` during startup**: A `known_bug` raised by `next_timer_ns` while apps are being opened can still hide an error from closing them.

## Local checks

```sh
pytest -c hosts/python/pyproject.toml hosts/python/tests -W error
mypy --strict hosts/python/src/tear_host
```
