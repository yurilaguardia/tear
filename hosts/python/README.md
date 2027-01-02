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

Run it with `tear test`:

```sh
tear test --host "python3 counter_host.py" --plant-bug
tear test --host "python3 counter_host.py" --fixed
```

## Concurrent rounds

Set `concurrency >= 2` on `TestInfo` to let `tear test --concurrency` submit multiple actions in one step:

- **`asyncio` hosts**: Implement `async def open / act / settle / close` on `Host`. Each trial runs on a single persistent `asyncio.Runner` (closed on `close`), and `Host.round` automatically launches all actions in a round concurrently with `async_round` (`asyncio.create_task` + `asyncio.gather`).
- **Multithreaded hosts**: Override `Host.round` and call `threaded_round(app, actions, fn, barrier=True)` to run each action on its own OS thread synchronized at a `threading.Barrier` so lock-free check-then-act races surface reliably.

## Local checks

```sh
pytest -c hosts/python/pyproject.toml hosts/python/tests -W error
ruff check hosts/python
mypy --strict hosts/python/src/tear_host
```
