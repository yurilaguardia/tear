# `tear` for Python

Deterministic property-based testing and whole-app model-based testing for Python (`>= 3.11`), backed by tear's native Rust engines. No Node, Bun, or Rust toolchain is needed at runtime.

## What you get

All four Python wheels are released together at the exact same version (matching `crates/tear-cli/Cargo.toml`):

| Package | Wheel tag | Install when you want |
|---|---|---|
| `tear` | `py3-none-any` | The complete Python workflow. Meta-package pinning `tear-pbt`, `tear-host`, and `tear-cli` at the same version so FFI ABI and host protocol versions cannot drift. |
| `tear-pbt` | `py3-none-<platform>` | Property-based testing (`tear_pbt`) inside `unittest` or `pytest`, without the CLI binary. Bundles `libtear_pbt_ffi` loaded via stdlib `ctypes`. |
| `tear-host` | `py3-none-any` | Pure-Python host protocol v4 helper (`tear_host`) with zero runtime dependencies. Installs on any OS or architecture, including remote or dial-in hosts. |
| `tear-cli` | `py3-none-<platform>` | The standalone native `tear` command (`bin/tear`, zero Python startup overhead) plus `tear_cli.binary_path()` and `python -m tear_cli`. |

All four packages require Python `>= 3.11` and have zero third-party runtime dependencies.

## Building wheels from a checkout

Both platform build scripts use only the Python `>= 3.11` standard library — no third-party Python build packages (`build`, `wheel`, `setuptools`, `hatchling`, `maturin`, or `auditwheel`) are required.

Because `tear-pbt` and `tear-cli` carry native Rust artifacts, build them with the platform scripts below rather than running `pip install ./pbt/python` or `pip install ./python/cli` directly from source.

Before building, you can verify version alignment across all four packages with:

```sh
python3 python/scripts/_wheel_builder.py --check
```

### macOS arm64 (Apple Silicon)

```sh
python3 python/scripts/build_macos_arm64.py
```

- **Outputs**: `python/dist/macos-arm64/` (`tear`, `tear_host`, `tear_pbt`, and `tear_cli`, tagged `macosx_11_0_arm64`).
- **Build requirements**: Python `>= 3.11`, Rust `1.98.1` with the `aarch64-apple-darwin` target (`rustup toolchain install 1.98.1 --profile minimal --target aarch64-apple-darwin`), and Xcode Command Line Tools (`clang`, `lipo`, `otool`).
- **Target platform**: macOS 11.0+ on Apple Silicon (`arm64`), linking only Apple system libraries.

### Linux x86_64

```sh
python3 python/scripts/build_linux_x86_64.py
```

- **Outputs**: `python/dist/linux-x86_64/` (`tear`, `tear_host`, `tear_pbt`, and `tear_cli`).
- **Build requirements**: Python `>= 3.11`, Rust `1.98.1` (`rustup toolchain install 1.98.1 --profile minimal`), and `build-essential` (`cc` and `readelf`) — zero third-party Python build packages required.
- **Target Linux versions**: x86_64 glibc Linux distributions whose glibc is at least the highest `GLIBC_2.XX` symbol version actually required by the binaries built on that machine, with a `manylinux_2_17_x86_64` floor and an optional versioned `manylinux_<major>_<minor>_x86_64` `--platform-tag` override (unversioned tags such as `linux_x86_64` and overrides lower than the detected symbol floor are rejected):
  - Built on **Ubuntu 22.04**: computes the actual required symbol floor (for example `manylinux_2_34_x86_64` observed on Ubuntu 22.04, running on Ubuntu 22.04+, Debian 12+, and other x86_64 distros with glibc `>= 2.34`).
  - Built on **Ubuntu 24.04**: tagged `manylinux_2_39_x86_64` (runs on Ubuntu 24.04+ and other x86_64 distros with glibc `>= 2.39`).
  - The script verifies with `readelf` that only PEP 600 baseline system libraries are linked and computes the tag automatically (override with a higher `--platform-tag <tag>` if needed).

## Installing from local wheels

Copy or point at your built wheels directory (shown as `./wheels` below — for example `python/dist/macos-arm64` or `python/dist/linux-x86_64`).

### With `pip`

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --no-index --find-links ./wheels tear
tear --version
```

To install only one component instead of all three, pass `tear-pbt`, `tear-host`, or `tear-cli` in place of `tear`.

### With `uv`

```sh
uv init my-tear-demo && cd my-tear-demo
uv add --no-index --find-links ../wheels tear
uv run tear --version
```

## Your first property test (`tear_pbt`)

Save the following as `test_props.py`. It uses only the Python standard library's `unittest` runner and `tear_pbt`:

```python
import os
import unittest

from tear_pbt import gen, given, settings


def clamp(value: int, lo: int, hi: int) -> int:
    if os.environ.get("PLANT_BUG") == "1" and value > 50:
        return value
    return max(lo, min(value, hi))


class TestClamp(unittest.TestCase):
    @given(gen.int(-1000, 1000))
    @settings(seed=42, max_runs=200, failure_dir="none")
    def test_clamp_stays_in_bounds(self, value: int) -> None:
        result = clamp(value, 0, 50)
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, 50)


if __name__ == "__main__":
    unittest.main()
```

Run it cleanly (passes):

```sh
python3 -m unittest test_props.py
```

Run it with the planted bug enabled — `tear_pbt` finds a failure, shrinks it to the minimal counterexample (`51`), and prints a `tpbt2_` replay token:

```sh
PLANT_BUG=1 python3 -m unittest test_props.py
```

Replay that exact shrunk counterexample with the printed `tpbt2_...` token:

```sh
PLANT_BUG=1 PBT_REPLAY=<TOKEN> python3 -m unittest test_props.py
```

`@given` works identically on plain functions under `pytest` (no `unittest.TestCase` subclass needed):

```python
from tear_pbt import gen, given


@given(gen.int(-1000, 1000), gen.int(-1000, 1000))
def test_addition_commutes(a: int, b: int) -> None:
    assert a + b == b + a
```

See [pbt/python/README.md](../pbt/python/README.md) for generators, `assume`/`collect`/`cover`/`target`, failure databases, and `PBT_*` environment variables.

## Your first whole-app test (`tear_host` + `tear test`)

Save the following as `counter.tear.py`. It wraps a stateful `CounterApp` as a `Host`, declares a `Test` that offers generated actions and checks both replies and final state, and serves host protocol v4 on the channel `tear` provides:

```python
from tear_host import (
    Choice,
    Host,
    HostCtx,
    Sent,
    Test,
    TestInfo,
    World,
    expect_eq,
    g,
    serve_tests,
)


class CounterApp:
    def __init__(self, bug: str | None) -> None:
        self.bug = bug
        self.total = 0

    def add(self, n: int) -> int:
        if self.bug == "drop-at-five" and self.total + n > 5:
            return self.total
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
        return TestInfo(id="counter", hosts=["app"], bug="drop-at-five", max_steps=20)

    def hosts(self) -> dict[str, Host[CounterApp, dict[str, int], int, int]]:
        return {"app": CounterHost()}

    def state(self) -> int:
        return 0

    def choices(self, w: World[int]) -> list[Choice[dict[str, int]]]:
        return [Choice.generated("add", g.object({"n": g.int(1, 5)}))]

    def act(self, w: World[int], action: dict[str, int]) -> None:
        w.state += action["n"]
        w.send("app", action)

    def reply(self, w: World[int], sent: Sent, reply: object) -> None:
        expect_eq("reply-matches-total", reply, w.state)

    def check(self, w: World[int]) -> None:
        expect_eq("total-agrees", w.app("app").total, w.state)


if __name__ == "__main__":
    serve_tests(CounterTest())
```

Run the fixed app (passes) — by file, or by passing the folder containing `*.tear.py` files:

```sh
tear test counter.tear.py --fixed
```

Run with the planted bug enabled — `tear` finds the failure, shrinks the action sequence, and prints a `tpbt1_` replay token:

```sh
tear test counter.tear.py --plant-bug
```

Replay that exact shrunk failure twice to confirm it reproduces identically:

```sh
tear test counter.tear.py --test counter --plant-bug --replay <TOKEN> --twice
```

## Concurrent rounds and more examples

Set `concurrency >= 2` on `TestInfo` to let `tear test --concurrency` issue multiple actions in the same step:

- **Multithreaded apps**: override `Host.round` and call `threaded_round(app, actions, fn, barrier=True)` to run each action on its own OS thread synchronized on a `threading.Barrier`.
- **`asyncio` apps**: implement `async def act` (and optionally `async def open`, `settle`, `close`); `Host.round` automatically launches actions concurrently with `async_round`.

For a complete concurrent example and API reference, see:

- [examples/reservations-py/](../examples/reservations-py/) — concurrent reservation host catching a real race with `tear test`
- [hosts/python/README.md](../hosts/python/README.md) — `tear_host` API overview
- [pbt/python/README.md](../pbt/python/README.md) — `tear_pbt` API overview
- [docs/architecture/python-packaging.md](../docs/architecture/python-packaging.md) — wheel layout, platform verification, and version alignment
