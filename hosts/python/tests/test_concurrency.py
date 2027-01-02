"""Tests for multithreaded (`threaded_round`) and `asyncio` (`async_round`) concurrent rounds."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tear_host import (
    ActRequest,
    CheckRequest,
    Choice,
    CloseRequest,
    ErrorKind,
    FrameReassembler,
    Host,
    HostCtx,
    Limits,
    OpenRequest,
    ReplaySchedule,
    Reply,
    Request,
    SettleRequest,
    StepSchedules,
    Test,
    TestInfo,
    World,
    async_round,
    decode_reassembled_reply,
    encode_request,
    expect_eq,
    serve_tests_streams,
    threaded_round,
)


def _run_requests(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    requests: Sequence[tuple[int, Request]],
) -> list[Reply]:
    inp = io.BytesIO(b"".join(encode_request(req_id, req) for req_id, req in requests))
    out = io.BytesIO()
    serve_tests_streams(tests, inp, out)
    lim = Limits()
    reassembler = FrameReassembler(limits=lim)
    replies: list[Reply] = []
    for raw_line in out.getvalue().splitlines(keepends=True):
        if not raw_line.strip():
            continue
        frame = reassembler.push_line(raw_line)
        if frame is not None:
            replies.append(decode_reassembled_reply(frame, lim))
    reassembler.check_eof()
    return replies


def _find_tear_bin() -> Path | None:
    env_bin = os.environ.get("TEAR_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    which_bin = shutil.which("tear")
    if which_bin:
        return Path(which_bin)
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / "target" / "release" / "tear",
        repo_root / "target" / "debug" / "tear",
    ):
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# 1. Unit tests for threaded_round & async_round helpers
# ---------------------------------------------------------------------------


def test_threaded_round_preserves_order_and_re_raises_first_error() -> None:
    assert threaded_round(object(), [], lambda _a, x: x) == []
    assert threaded_round(10, [3], lambda a, x: a + x) == [13]

    out = threaded_round(10, [1, 2, 3, 4], lambda a, x: a + x)
    assert out == [11, 12, 13, 14]

    finished = threading.Event()

    def _work(_app: None, idx: int) -> int:
        if idx == 0:
            raise ValueError("boom-0")
        if idx == 1:
            time.sleep(0.01)
            finished.set()
            raise RuntimeError("boom-1")
        return idx

    with pytest.raises(ValueError, match="boom-0"):
        threaded_round(None, [0, 1, 2], _work, barrier=True)
    # All threads were joined before raising.
    assert finished.is_set()


def test_async_round_preserves_order_and_re_raises_first_error() -> None:
    async def _run() -> None:
        assert await async_round(None, [], lambda _a, x: x) == []

        async def _delayed(base: int, x: int) -> int:
            await asyncio.sleep(0.005 * (3 - x))
            return base + x

        res = await async_round(100, [1, 2, 3], _delayed)
        assert res == [101, 102, 103]

        async def _failing(_app: None, x: int) -> int:
            await asyncio.sleep(0.005 if x == 0 else 0.001)
            if x in (0, 1):
                raise ValueError(f"fail-{x}")
            return x

        with pytest.raises(ValueError, match="fail-0"):
            await async_round(None, [0, 1, 2], _failing)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Threaded concurrent round: check-then-act race
# ---------------------------------------------------------------------------


class _ThreadedLedger:
    def __init__(self, bug: str | None) -> None:
        self.bug = bug
        self.balance = 0
        self._lock = threading.Lock()

    def deposit(self, amount: int) -> int:
        if self.bug == "race":
            current = self.balance
            time.sleep(0.01)
            self.balance = current + amount
            return self.balance
        with self._lock:
            current = self.balance
            time.sleep(0.002)
            self.balance = current + amount
            return self.balance


class _ThreadedLedgerHost(Host[_ThreadedLedger, dict[str, int], int, dict[str, int]]):
    def open(self, ctx: HostCtx) -> _ThreadedLedger:
        return _ThreadedLedger(ctx.bug)

    def act(
        self, app: _ThreadedLedger, action: dict[str, int], ctx: HostCtx
    ) -> int:
        return app.deposit(action["amount"])

    def round(
        self, app: _ThreadedLedger, actions: list[dict[str, int]], ctx: HostCtx
    ) -> list[int]:
        return threaded_round(
            app, actions, lambda a, act: a.deposit(act["amount"]), barrier=True
        )

    def observe(self, app: _ThreadedLedger, ctx: HostCtx) -> dict[str, int]:
        return {"balance": app.balance}


class _ThreadedLedgerTest(Test[int, dict[str, int]]):
    def info(self) -> TestInfo:
        return TestInfo(
            id="threaded-ledger",
            hosts=[],
            bug="race",
            concurrency=3,
            max_steps=8,
        )

    def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
        return {"ledger": _ThreadedLedgerHost()}

    def state(self) -> int:
        return 0

    def choices(self, w: World[int]) -> list[Choice[dict[str, int]]]:
        return [Choice.exact({"amount": 1}), Choice.exact({"amount": 2})]

    def act(self, w: World[int], action: dict[str, int]) -> None:
        w.state += action["amount"]
        w.send("ledger", action)

    def check(self, w: World[int]) -> None:
        expect_eq("balance-agrees", w.app("ledger").balance, w.state)


def test_threaded_concurrent_round_catches_race_and_passes_when_fixed() -> None:
    sched3 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=3))
    reqs = [
        (1, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="", bug=None)),
        (2, ActRequest(node="main", now_ns=200, action={"amount": 1}, schedules=sched3)),
        (3, ActRequest(node="main", now_ns=200, action={"amount": 2}, schedules=sched3)),
        (4, ActRequest(node="main", now_ns=200, action={"amount": 3}, schedules=sched3)),
        (5, SettleRequest(node="main", now_ns=200)),
        (6, CheckRequest(now_ns=200, calls=[])),
        (7, CloseRequest()),
    ]

    # Fixed version passes cleanly with balance == 6.
    fixed_replies = _run_requests(_ThreadedLedgerTest(), reqs)
    assert all(r.ok for r in fixed_replies)
    assert fixed_replies[4].result == {"balance": 6}

    # Buggy version loses concurrent updates across barrier-synchronized threads.
    buggy_reqs = [
        (1, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="race")),
        *reqs[1:],
    ]
    buggy_replies = _run_requests(_ThreadedLedgerTest(), buggy_reqs)
    check_reply = buggy_replies[5]
    assert check_reply.ok is False
    assert check_reply.error is not None
    assert check_reply.error.kind is ErrorKind.ASSERT
    assert check_reply.failure is not None
    assert check_reply.failure.name == "balance-agrees"
    assert check_reply.failure.expected == 6
    assert isinstance(check_reply.failure.observed, int)
    assert check_reply.failure.observed < 6


# ---------------------------------------------------------------------------
# 3. asyncio concurrent round + persistent per-trial event loop
# ---------------------------------------------------------------------------


class _AsyncAccount:
    def __init__(self, bug: str | None) -> None:
        self.bug = bug
        self.balance = 0
        self.lock = asyncio.Lock()
        self.loop_ids: dict[str, int] = {}

    async def deposit(self, amount: int) -> int:
        self.loop_ids["act"] = id(asyncio.get_running_loop())
        if self.bug == "race":
            current = self.balance
            await asyncio.sleep(0)
            self.balance = current + amount
            return self.balance
        async with self.lock:
            current = self.balance
            await asyncio.sleep(0)
            self.balance = current + amount
            return self.balance


class _AsyncAccountHost(Host[_AsyncAccount, dict[str, int], int, dict[str, int]]):
    def __init__(self) -> None:
        self.last_app: _AsyncAccount | None = None

    async def open(self, ctx: HostCtx) -> _AsyncAccount:
        app = _AsyncAccount(ctx.bug)
        app.loop_ids["open"] = id(asyncio.get_running_loop())
        self.last_app = app
        return app

    async def act(
        self, app: _AsyncAccount, action: dict[str, int], ctx: HostCtx
    ) -> int:
        # Default Host.round automatically runs this concurrently via async_round!
        return await app.deposit(action["amount"])

    def observe(self, app: _AsyncAccount, ctx: HostCtx) -> dict[str, int]:
        return {"balance": app.balance}

    async def settle(self, app: _AsyncAccount, ctx: HostCtx) -> None:
        app.loop_ids["settle"] = id(asyncio.get_running_loop())
        await asyncio.sleep(0)

    async def close(self, app: _AsyncAccount, ctx: HostCtx) -> None:
        app.loop_ids["close"] = id(asyncio.get_running_loop())
        await asyncio.sleep(0)


class _AsyncAccountTest(Test[int, dict[str, int]]):
    def __init__(self) -> None:
        self.account_host = _AsyncAccountHost()

    def info(self) -> TestInfo:
        return TestInfo(
            id="async-account",
            hosts=[],
            bug="race",
            concurrency=3,
            max_steps=8,
        )

    def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
        return {"acct": self.account_host}

    def state(self) -> int:
        return 0

    def choices(self, w: World[int]) -> list[Choice[dict[str, int]]]:
        return [Choice.exact({"amount": 1}), Choice.exact({"amount": 2})]

    def act(self, w: World[int], action: dict[str, int]) -> None:
        w.state += action["amount"]
        w.send("acct", action)

    def check(self, w: World[int]) -> None:
        expect_eq("balance-agrees", w.app("acct").balance, w.state)


def test_async_concurrent_round_uses_single_persistent_loop_and_catches_race() -> None:
    sched3 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=3))
    reqs = [
        (1, OpenRequest(seed=7, now_ns=100, nodes=["main"], urls={}, data_dir="", bug=None)),
        (2, ActRequest(node="main", now_ns=200, action={"amount": 1}, schedules=sched3)),
        (3, ActRequest(node="main", now_ns=200, action={"amount": 2}, schedules=sched3)),
        (4, ActRequest(node="main", now_ns=200, action={"amount": 3}, schedules=sched3)),
        (5, SettleRequest(node="main", now_ns=200)),
        (6, CheckRequest(now_ns=200, calls=[])),
        (7, CloseRequest()),
    ]

    # Fixed version passes AND runs every async hook on the exact same event loop!
    fixed_test = _AsyncAccountTest()
    fixed_replies = _run_requests(fixed_test, reqs)
    assert all(r.ok for r in fixed_replies)
    assert fixed_replies[4].result == {"balance": 6}
    app = fixed_test.account_host.last_app
    assert app is not None
    assert set(app.loop_ids.keys()) == {"open", "act", "settle", "close"}
    assert len(set(app.loop_ids.values())) == 1

    # Buggy version deterministically loses updates across `await asyncio.sleep(0)`.
    buggy_reqs = [
        (1, OpenRequest(seed=7, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="race")),
        *reqs[1:],
    ]
    buggy_test = _AsyncAccountTest()
    buggy_replies = _run_requests(buggy_test, buggy_reqs)
    check_reply = buggy_replies[5]
    assert check_reply.ok is False
    assert check_reply.error is not None
    assert check_reply.error.kind is ErrorKind.ASSERT
    assert check_reply.failure is not None
    assert check_reply.failure.name == "balance-agrees"
    assert check_reply.failure.expected == 6
    assert check_reply.failure.observed == 3


def test_sync_def_act_returning_awaitable_still_runs_concurrently() -> None:
    class _AwaitableHost(Host[_AsyncAccount, dict[str, int], int, None]):
        def open(self, ctx: HostCtx) -> _AsyncAccount:
            return _AsyncAccount(ctx.bug)

        def act(
            self, app: _AsyncAccount, action: dict[str, int], ctx: HostCtx
        ) -> Any:
            return app.deposit(action["amount"])

    class _AwaitableTest(Test[int, dict[str, int]]):
        def info(self) -> TestInfo:
            return TestInfo(id="awaitable-act", hosts=[], bug="race", concurrency=2)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"acct": _AwaitableHost()}

        def state(self) -> int:
            return 0

        def choices(self, w: World[int]) -> list[Choice[dict[str, int]]]:
            return [Choice.exact({"amount": 1})]

        def act(self, w: World[int], action: dict[str, int]) -> None:
            w.state += action["amount"]
            w.send("acct", action)

        def check(self, w: World[int]) -> None:
            expect_eq("balance-agrees", w.app("acct").balance, w.state)

    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    replies = _run_requests(
        _AwaitableTest(),
        [
            (1, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="race")),
            (2, ActRequest(node="main", now_ns=200, action={"amount": 1}, schedules=sched2)),
            (3, ActRequest(node="main", now_ns=200, action={"amount": 2}, schedules=sched2)),
            (4, CheckRequest(now_ns=200, calls=[])),
            (5, CloseRequest()),
        ],
    )
    # Concurrent race caught even though Host.act was a sync def returning a coroutine!
    assert replies[3].ok is False
    assert replies[3].failure is not None
    assert replies[3].failure.name == "balance-agrees"
    assert replies[3].failure.expected == 3
    assert replies[3].failure.observed == 2


# ---------------------------------------------------------------------------
# 4. End-to-end concurrency verification against the real `tear` binary
# ---------------------------------------------------------------------------


def _run_tear_cli(
    tear_bin: Path,
    script: Path,
    extra_args: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )
    host_cmd = f"{sys.executable} {script}"
    return subprocess.run(
        [str(tear_bin), "test", "--host", host_cmd, *extra_args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_end_to_end_threaded_race_with_tear_cli(tmp_path: Path) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    script = tmp_path / "threaded_race_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import threading
            import time
            from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests, threaded_round


            class ThreadedLedger:
                def __init__(self, bug):
                    self.bug = bug
                    self.balance = 0
                    self._lock = threading.Lock()

                def deposit(self, amount):
                    if self.bug == "race":
                        cur = self.balance
                        time.sleep(0.01)
                        self.balance = cur + amount
                        return self.balance
                    with self._lock:
                        cur = self.balance
                        time.sleep(0.001)
                        self.balance = cur + amount
                        return self.balance


            class LedgerHost(Host):
                def open(self, ctx: HostCtx):
                    return ThreadedLedger(ctx.bug)

                def act(self, app, action, ctx: HostCtx):
                    return app.deposit(action["amount"])

                def round(self, app, actions, ctx: HostCtx):
                    return threaded_round(app, actions, lambda a, act: a.deposit(act["amount"]), barrier=True)

                def observe(self, app, ctx: HostCtx):
                    return {"balance": app.balance}


            class LedgerTest(Test):
                def info(self) -> TestInfo:
                    return TestInfo(
                        id="threaded-race",
                        hosts=[],
                        bug="race",
                        concurrency=3,
                        max_steps=6,
                    )

                def hosts(self):
                    return {"ledger": LedgerHost()}

                def state(self):
                    return 0

                def choices(self, w: World):
                    return [Choice.exact({"amount": 1}), Choice.exact({"amount": 2})]

                def act(self, w: World, action):
                    w.state += action["amount"]
                    w.send("ledger", action)

                def check(self, w: World):
                    expect_eq("balance-agrees", w.app("ledger").balance, w.state)


            if __name__ == "__main__":
                serve_tests(LedgerTest())
            """
        ),
        encoding="utf-8",
    )

    fixed = _run_tear_cli(
        tear_bin,
        script,
        ["--fixed", "--concurrency", "3", "--runs", "10", "--json"],
    )
    assert fixed.returncode == 0, f"fixed failed: {fixed.stdout}\n{fixed.stderr}"

    buggy = _run_tear_cli(
        tear_bin,
        script,
        ["--plant-bug", "--concurrency", "3", "--runs", "15", "--json"],
    )
    assert buggy.returncode == 1, f"buggy did not fail: {buggy.stdout}\n{buggy.stderr}"
    report = json.loads(buggy.stdout)
    assert report["testId"] == "threaded-race"
    assert report["failedRuns"] == 1
    assert report["failure"]["kind"]["kind"] == "assert"
    assert report["failure"]["kind"]["name"] == "balance-agrees"
    token = report["failure"]["replayToken"]
    assert token.startswith("tpbt1_")

    replay = _run_tear_cli(
        tear_bin,
        script,
        [
            "--test",
            "threaded-race",
            "--plant-bug",
            "--concurrency",
            "3",
            "--replay",
            token,
            "--json",
        ],
    )
    assert replay.returncode == 1, f"replay did not reproduce: {replay.stdout}\n{replay.stderr}"
    replay_report = json.loads(replay.stdout)
    assert replay_report["failure"]["kind"]["name"] == "balance-agrees"


def test_end_to_end_asyncio_race_shrink_and_replay_twice_with_tear_cli(
    tmp_path: Path,
) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    script = tmp_path / "async_race_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import asyncio
            from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests


            class AsyncAccount:
                def __init__(self, bug):
                    self.bug = bug
                    self.balance = 0
                    self.lock = asyncio.Lock()

                async def deposit(self, amount):
                    if self.bug == "race":
                        cur = self.balance
                        await asyncio.sleep(0)
                        self.balance = cur + amount
                        return self.balance
                    async with self.lock:
                        cur = self.balance
                        await asyncio.sleep(0)
                        self.balance = cur + amount
                        return self.balance


            class AsyncAccountHost(Host):
                async def open(self, ctx: HostCtx):
                    return AsyncAccount(ctx.bug)

                async def act(self, app, action, ctx: HostCtx):
                    return await app.deposit(action["amount"])

                def observe(self, app, ctx: HostCtx):
                    return {"balance": app.balance}

                async def settle(self, app, ctx: HostCtx):
                    await asyncio.sleep(0)

                async def close(self, app, ctx: HostCtx):
                    await asyncio.sleep(0)


            class AsyncAccountTest(Test):
                def info(self) -> TestInfo:
                    return TestInfo(
                        id="async-race",
                        hosts=[],
                        bug="race",
                        concurrency=3,
                        max_steps=8,
                    )

                def hosts(self):
                    return {"acct": AsyncAccountHost()}

                def state(self):
                    return 0

                def choices(self, w: World):
                    return [Choice.exact({"amount": 1}), Choice.exact({"amount": 2})]

                def act(self, w: World, action):
                    w.state += action["amount"]
                    w.send("acct", action)

                def check(self, w: World):
                    expect_eq("balance-agrees", w.app("acct").balance, w.state)


            if __name__ == "__main__":
                serve_tests(AsyncAccountTest())
            """
        ),
        encoding="utf-8",
    )

    # 1. Fixed variant passes.
    fixed = _run_tear_cli(
        tear_bin,
        script,
        ["--fixed", "--concurrency", "3", "--runs", "15", "--json"],
    )
    assert fixed.returncode == 0, f"fixed failed: {fixed.stdout}\n{fixed.stderr}"

    # 2. Buggy variant fails and shrinks.
    buggy = _run_tear_cli(
        tear_bin,
        script,
        ["--plant-bug", "--concurrency", "3", "--runs", "20", "--json"],
    )
    assert buggy.returncode == 1, f"buggy did not fail: {buggy.stdout}\n{buggy.stderr}"
    report = json.loads(buggy.stdout)
    assert report["testId"] == "async-race"
    assert report["failedRuns"] == 1
    assert report["failure"]["kind"]["kind"] == "assert"
    assert report["failure"]["kind"]["name"] == "balance-agrees"
    token = report["failure"]["replayToken"]
    assert token.startswith("tpbt1_")

    # 3. Deterministic replay --twice reproduces identically!
    replay = _run_tear_cli(
        tear_bin,
        script,
        [
            "--test",
            "async-race",
            "--plant-bug",
            "--concurrency",
            "3",
            "--replay",
            token,
            "--twice",
            "--json",
        ],
    )
    assert replay.returncode == 1, f"replay --twice failed: {replay.stdout}\n{replay.stderr}"
    replay_report = json.loads(replay.stdout)
    assert replay_report["failure"]["kind"]["name"] == "balance-agrees"


def test_cancelled_error_in_hooks_returns_defect_and_keeps_host_warm() -> None:
    class _CancelHost(Host[dict[str, str | None], str, str, None]):
        async def open(self, ctx: HostCtx) -> dict[str, str | None]:
            if ctx.bug == "cancel-open":
                task = asyncio.create_task(asyncio.sleep(10))
                task.cancel()
                await task
            return {"phase": ctx.bug}

        async def act(self, app: dict[str, str | None], action: str, ctx: HostCtx) -> str:
            if action == "cancel":
                task = asyncio.create_task(asyncio.sleep(10))
                task.cancel()
                await task
            return "ok"

        async def settle(self, app: dict[str, str | None], ctx: HostCtx) -> None:
            if app["phase"] == "cancel-settle":
                app["phase"] = None
                task = asyncio.create_task(asyncio.sleep(10))
                task.cancel()
                await task

        async def close(self, app: dict[str, str | None], ctx: HostCtx) -> None:
            if app["phase"] == "cancel-close":
                task = asyncio.create_task(asyncio.sleep(10))
                task.cancel()
                await task

    class _CancelTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="cancel-test", hosts=[], concurrency=2)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _CancelHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("ok"), Choice.exact("cancel")]

        def act(self, w: World[None], action: str) -> None:
            w.send("svc", action)

    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    replies = _run_requests(
        _CancelTest(),
        [
            # 1. CancelledError in open -> defect, host remains warm
            (1, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="cancel-open")),
            # 2. Normal open succeeds on same warm connection
            (2, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="", bug=None)),
            # 3. CancelledError in single act -> defect
            (3, ActRequest(node="main", now_ns=200, action="cancel")),
            # 4-5. CancelledError in concurrent round -> defect on both replies
            (4, ActRequest(node="main", now_ns=300, action="ok", schedules=sched2)),
            (5, ActRequest(node="main", now_ns=300, action="cancel", schedules=sched2)),
            # 6. Close succeeds cleanly
            (6, CloseRequest()),
            # 7. CancelledError in settle during open -> defect
            (7, OpenRequest(seed=2, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="cancel-settle")),
            # 8-9. CancelledError in close -> defect on close, then warm next open works
            (8, OpenRequest(seed=3, now_ns=100, nodes=["main"], urls={}, data_dir="", bug="cancel-close")),
            (9, CloseRequest()),
            # 10-11. Host is still warm and usable after cancel-close
            (10, OpenRequest(seed=4, now_ns=100, nodes=["main"], urls={}, data_dir="", bug=None)),
            (11, CloseRequest()),
        ],
    )
    assert replies[0].ok is False and replies[0].error is not None
    assert replies[0].error.kind is ErrorKind.DEFECT
    assert replies[1].ok is True
    assert replies[2].ok is False and replies[2].error is not None
    assert replies[2].error.kind is ErrorKind.DEFECT
    assert replies[3].ok is False and replies[3].error is not None
    assert replies[3].error.kind is ErrorKind.DEFECT
    assert replies[4].ok is False and replies[4].error is not None
    assert replies[4].error.kind is ErrorKind.DEFECT
    assert replies[5].ok is True
    assert replies[6].ok is False and replies[6].error is not None
    assert replies[6].error.kind is ErrorKind.DEFECT
    assert replies[7].ok is True
    assert replies[8].ok is False and replies[8].error is not None
    assert replies[8].error.kind is ErrorKind.DEFECT
    assert replies[9].ok is True
    assert replies[10].ok is True


def test_host_hooks_returning_gather_create_task_and_running_loop_futures() -> None:
    async def _inc(app: list[int]) -> int:
        await asyncio.sleep(0)
        app[0] += 1
        return 1

    for mode in ("gather-sync-open", "gather-async-open", "create-task", "running-loop-task"):

        class _FutureHost(Host[list[int], str, Any, None]):
            def __init__(self, m: str) -> None:
                self._mode = m

            if mode == "gather-sync-open":

                def open(self, ctx: HostCtx) -> list[int]:
                    return [0]

            else:

                async def open(self, ctx: HostCtx) -> list[int]:
                    return [0]

            def act(self, app: list[int], action: str, ctx: HostCtx) -> Any:
                if self._mode in ("gather-sync-open", "gather-async-open"):
                    return asyncio.gather(_inc(app))
                if self._mode == "create-task":
                    return asyncio.create_task(_inc(app))
                return asyncio.get_running_loop().create_task(_inc(app))

        class _FutureTest(Test[int, str]):
            def __init__(self, m: str) -> None:
                self._m = m

            def info(self) -> TestInfo:
                return TestInfo(id=f"future-{self._m}", hosts=[], concurrency=2)

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"db": _FutureHost(self._m)}

            def state(self) -> int:
                return 0

            def choices(self, w: World[int]) -> list[Choice[str]]:
                return [Choice.exact("add")]

            def act(self, w: World[int], action: str) -> None:
                w.send("db", action)
                w.state += 1

            def check(self, w: World[int]) -> None:
                expect_eq("count", w.app("db")[0], w.state)

        sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
        # Run two consecutive warm trials to confirm clean loop lifecycle across trials.
        reqs: list[tuple[int, Request]] = []
        req_id = 1
        for seed in (1, 2):
            reqs.extend(
                [
                    (req_id, OpenRequest(seed=seed, now_ns=100, nodes=["main"], urls={}, data_dir="")),
                    (req_id + 1, ActRequest(node="main", now_ns=200, action="add", schedules=sched2)),
                    (req_id + 2, ActRequest(node="main", now_ns=200, action="add", schedules=sched2)),
                    (req_id + 3, CheckRequest(now_ns=200, calls=[])),
                    (req_id + 4, CloseRequest()),
                ]
            )
            req_id += 5
        replies = _run_requests(_FutureTest(mode), reqs)
        assert all(r.ok for r in replies), f"mode={mode} failed: {[r.error for r in replies if not r.ok]}"


def test_uncaught_exception_in_loop_callback_and_detached_task_fails_trial() -> None:
    for mode, expected_kind, expected_name in [
        ("callback-assert", ErrorKind.ASSERT, "unique-id"),
        ("task-assert", ErrorKind.ASSERT, "unique-id"),
        ("task-cycle-assert", ErrorKind.ASSERT, "unique-id"),
        ("callback-defect", ErrorKind.DEFECT, None),
        ("task-defect", ErrorKind.DEFECT, None),
    ]:

        class _LateHost(Host[dict[str, int], str, int, None]):
            def __init__(self, m: str) -> None:
                self._mode = m

            def open(self, ctx: HostCtx) -> dict[str, int]:
                return {"n": 0}

            async def act(self, app: dict[str, int], action: str, ctx: HostCtx) -> int:
                done = asyncio.Event()

                def _fail() -> None:
                    try:
                        if self._mode.endswith("assert"):
                            expect_eq("unique-id", 1, 2)
                        else:
                            raise RuntimeError("background boom")
                    finally:
                        done.set()

                async def _job() -> None:
                    if self._mode == "task-cycle-assert":
                        _self_ref = asyncio.current_task()
                        assert _self_ref is not None
                    _fail()

                if self._mode.startswith("callback"):
                    asyncio.get_running_loop().call_soon(_fail)
                else:
                    asyncio.create_task(_job())

                await done.wait()
                app["n"] += 1
                return app["n"]

        class _LateTest(Test[None, str]):
            def __init__(self, m: str) -> None:
                self._m = m

            def info(self) -> TestInfo:
                return TestInfo(id=f"late-{self._m}", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"svc": _LateHost(self._m)}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("write")]

            def act(self, w: World[None], action: str) -> None:
                w.send("svc", action)

        replies = _run_requests(
            _LateTest(mode),
            [
                (1, OpenRequest(seed=1, now_ns=100, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=200, action="write")),
                (3, CloseRequest()),
            ],
        )
        assert replies[0].ok is True
        assert replies[1].ok is False, f"mode={mode} silently passed!"
        assert replies[1].error is not None
        assert replies[1].error.kind is expected_kind
        if expected_name is not None:
            assert replies[1].failure is not None
            assert replies[1].failure.name == expected_name
        else:
            assert "background boom" in replies[1].error.message
        assert replies[2].ok is True
