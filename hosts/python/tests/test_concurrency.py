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
    TurnRequest,
    World,
    async_round,
    decode_reassembled_reply,
    encode_request,
    expect_eq,
    known_bug,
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

    for mode in (
        "gather-sync-open",
        "gather-async-open",
        "create-task",
        "running-loop-task",
        "sync-lazy-coro",
        "sync-same-loop-future",
    ):

        class _FutureHost(Host[dict[str, Any], str, Any, None]):
            def __init__(self, m: str) -> None:
                self._mode = m

            if mode in ("gather-sync-open", "sync-lazy-coro"):

                def open(self, ctx: HostCtx) -> dict[str, Any]:
                    return {"count": [0], "loop": None}

            else:

                async def open(self, ctx: HostCtx) -> dict[str, Any]:
                    return {"count": [0], "loop": asyncio.get_running_loop()}

            if mode in ("sync-lazy-coro", "sync-same-loop-future"):

                def act(self, app: dict[str, Any], action: str, ctx: HostCtx) -> Any:
                    if self._mode == "sync-lazy-coro":
                        return _inc(app["count"])
                    loop = app["loop"]
                    assert loop is not None
                    fut: asyncio.Future[int] = loop.create_future()
                    app["count"][0] += 1
                    fut.set_result(1)
                    return fut

            else:

                async def act(self, app: dict[str, Any], action: str, ctx: HostCtx) -> Any:
                    if self._mode in ("gather-sync-open", "gather-async-open"):
                        return await asyncio.gather(_inc(app["count"]))
                    if self._mode == "create-task":
                        return await asyncio.create_task(_inc(app["count"]))
                    return await asyncio.get_running_loop().create_task(_inc(app["count"]))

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
                expect_eq("count", w.app("db")["count"][0], w.state)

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
                (3, SettleRequest(node="main", now_ns=200)),
                (4, CloseRequest()),
            ],
        )
        assert replies[0].ok is True
        failures = [r for r in (replies[1], replies[2]) if not r.ok]
        assert len(failures) == 1, f"mode={mode} silently passed or failed twice: {[r.ok for r in replies]}"
        failed = failures[0]
        assert failed.error is not None
        assert failed.error.kind is expected_kind
        if expected_name is not None:
            assert failed.failure is not None
            assert failed.failure.name == expected_name
        else:
            assert "background boom" in failed.error.message
        assert replies[3].ok is True


def test_open_callback_error_rolls_back_returned_app_and_prior_hosts() -> None:
    leases: list[str] = []
    events: list[str] = []

    def _fail() -> None:
        expect_eq("background", 1, 2)

    class _LeaseHost(Host[list[str], str, int, None]):
        def open(self, ctx: HostCtx) -> Any:
            return self._acquire(ctx)

        async def _acquire(self, ctx: HostCtx) -> list[str]:
            expect_eq("pool-empty", len(leases), 0)
            leases.append("conn")
            events.append(f"open:{ctx.seed}")
            if ctx.seed == 1:
                asyncio.get_running_loop().call_soon(_fail)
            return []

        def act(self, app: list[str], action: str, ctx: HostCtx) -> int:
            return 1

        def close(self, app: list[str], ctx: HostCtx) -> None:
            events.append(f"close:{ctx.seed}")
            leases.pop()

    class _LeaseTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="lease-rollback", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"app": _LeaseHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("save")]

        def act(self, w: World[None], action: str) -> None:
            w.send("app", action)

    # Seed 1 fails open via scheduled callback -> app must STILL be closed (lease released),
    # so seeds 2 and 3 pass cleanly on the same warm connection!
    replies = _run_requests(
        _LeaseTest(),
        [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, OpenRequest(seed=2, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (3, CloseRequest()),
            (4, OpenRequest(seed=3, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (5, CloseRequest()),
        ],
    )
    assert replies[0].ok is False and replies[0].failure is not None
    assert replies[0].failure.name == "background"
    assert replies[1].ok is True, f"seed 2 poisoned: {replies[1].error}"
    assert replies[2].ok is True
    assert replies[3].ok is True, f"seed 3 poisoned: {replies[3].error}"
    assert replies[4].ok is True
    assert leases == []
    assert events == ["open:1", "close:1", "open:2", "close:2", "open:3", "close:3"]

    # Variation 2: two hosts where host 1 opens cleanly and host 2 returns app while scheduling
    # a failing callback -> BOTH host 2 and host 1 must close in reverse declaration order!
    # Also verify None-returning host 2 still closes on callback error.
    for h2_return in ("app2", None):
        two_events: list[str] = []

        class _H1(Host[str, str, str, None]):
            def open(self, ctx: HostCtx) -> str:
                two_events.append("open:h1")
                return "app1"

            def act(self, app: str, action: str, ctx: HostCtx) -> str:
                return "ok"

            def close(self, app: str, ctx: HostCtx) -> None:
                two_events.append("close:h1")

        class _H2(Host[Any, str, str, None]):
            async def open(self, ctx: HostCtx) -> Any:
                two_events.append("open:h2")
                if ctx.bug == "raise-direct":
                    raise RuntimeError("h2 boom")
                asyncio.get_running_loop().call_soon(_fail)
                return h2_return

            def act(self, app: Any, action: str, ctx: HostCtx) -> str:
                return "ok"

            def close(self, app: Any, ctx: HostCtx) -> None:
                two_events.append(f"close:h2:{app!r}")

        class _TwoHostTest(Test[None, str]):
            def info(self) -> TestInfo:
                return TestInfo(id="two-host-cb", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"h1": _H1(), "h2": _H2()}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("x")]

            def act(self, w: World[None], action: str) -> None:
                w.send("h1", action)

        r_two = _run_requests(
            _TwoHostTest(),
            [(1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir=""))],
        )
        assert r_two[0].ok is False and r_two[0].failure is not None
        assert r_two[0].failure.name == "background"
        assert two_events == ["open:h1", "open:h2", f"close:h2:{h2_return!r}", "close:h1"]

        # Direct exception in h2.open (never returned) closes ONLY h1, not h2.
        two_events.clear()
        r_direct = _run_requests(
            _TwoHostTest(),
            [(1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="", bug="raise-direct"))],
        )
        assert r_direct[0].ok is False
        assert two_events == ["open:h1", "open:h2", "close:h1"]


def test_sync_host_hooks_using_asyncio_run_and_lazy_coroutines_succeed() -> None:
    async def _save(val: int = 1) -> int:
        await asyncio.sleep(0)
        return val

    for mode in ("run-open", "run-act", "run-all", "unwrapped", "mixed-async-open-sync-run"):
        log: list[str] = []

        class _SyncRunHost(Host[list[int], int, int, None]):
            def __init__(self, m: str) -> None:
                self._m = m

            if mode == "mixed-async-open-sync-run":

                async def open(self, ctx: HostCtx) -> list[int]:
                    await asyncio.sleep(0)
                    return [0]

            else:

                def open(self, ctx: HostCtx) -> Any:
                    if self._m in ("run-open", "run-all"):
                        v = asyncio.run(_save(10))
                        return [v]
                    if self._m == "unwrapped":

                        async def _open_async() -> list[int]:
                            return [await _save(10)]

                        return _open_async()
                    return [0]

            def act(self, app: list[int], action: int, ctx: HostCtx) -> Any:
                if self._m in ("run-act", "run-all", "mixed-async-open-sync-run"):
                    v = asyncio.run(_save(action))
                    app[0] += v
                    return app[0]
                if self._m == "unwrapped":

                    async def _act_async() -> int:
                        v = await _save(action)
                        app[0] += v
                        return app[0]

                    return _act_async()
                app[0] += action
                return app[0]

            def settle(self, app: list[int], ctx: HostCtx) -> None:
                if self._m == "run-all":
                    log.append(f"settle:{asyncio.run(_save(app[0]))}")

            def close(self, app: list[int], ctx: HostCtx) -> None:
                if self._m in ("run-all", "mixed-async-open-sync-run"):
                    log.append(f"close:{asyncio.run(_save(app[0]))}")

        class _SyncRunTest(Test[None, int]):
            def __init__(self, m: str) -> None:
                self._m = m

            def info(self) -> TestInfo:
                return TestInfo(id=f"sync-run-{self._m}", hosts=[], concurrency=2)

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"svc": _SyncRunHost(self._m)}

            def choices(self, w: World[None]) -> list[Choice[int]]:
                return [Choice.exact(1)]

            def act(self, w: World[None], action: int) -> None:
                w.send("svc", action)

        sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
        replies = _run_requests(
            _SyncRunTest(mode),
            [
                (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=10, action=1)),
                (3, ActRequest(node="main", now_ns=20, action=2, schedules=sched2)),
                (4, ActRequest(node="main", now_ns=20, action=3, schedules=sched2)),
                (5, SettleRequest(node="main", now_ns=30)),
                (6, CloseRequest()),
                # Second warm trial
                (7, OpenRequest(seed=2, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (8, ActRequest(node="main", now_ns=10, action=5)),
                (9, CloseRequest()),
            ],
        )
        assert all(r.ok for r in replies), (
            f"mode={mode} failed: {[(r.id, r.error) for r in replies if not r.ok]}"
        )

    # Foreign-loop Future returned by sync def hook raises deterministic DEFECT without creating Runner.
    other_loop = asyncio.new_event_loop()
    try:

        class _ForeignFutureHost(Host[int, str, Any, None]):
            def open(self, ctx: HostCtx) -> int:
                return 0

            def act(self, app: int, action: str, ctx: HostCtx) -> Any:
                return other_loop.create_future()

        class _ForeignFutureTest(Test[None, str]):
            def info(self) -> TestInfo:
                return TestInfo(id="foreign-fut", hosts=[], concurrency=2)

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"svc": _ForeignFutureHost()}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("x")]

            def act(self, w: World[None], action: str) -> None:
                w.send("svc", action)

        r_foreign = _run_requests(
            _ForeignFutureTest(),
            [
                (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=10, action="x")),
                (3, CloseRequest()),
                (4, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (5, ActRequest(node="main", now_ns=10, action="x")),
                (6, CloseRequest()),
            ],
        )
        assert r_foreign[1].ok is False and r_foreign[1].error is not None
        assert r_foreign[1].error.kind is ErrorKind.DEFECT
        assert "async def" in r_foreign[1].error.message
        assert r_foreign[4].ok is False and r_foreign[4].error is not None
        assert r_foreign[4].error.message == r_foreign[1].error.message
        assert r_foreign[2].ok is True and r_foreign[5].ok is True
    finally:
        other_loop.close()


def test_retained_failed_background_task_fails_trial_without_gc() -> None:
    def _fail() -> None:
        expect_eq("background", 1, 2)

    for mode in ("kept", "detached", "awaited", "release", "handled", "settle-handled"):

        class _TaskHost(Host[list[asyncio.Task[Any]], str, int, None]):
            def __init__(self, m: str) -> None:
                self._m = m

            def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
                return []

            async def act(
                self, app: list[asyncio.Task[Any]], action: str, ctx: HostCtx
            ) -> int:
                if ctx.seed != 1:
                    return 1
                done = asyncio.Event()

                async def _job() -> None:
                    try:
                        _fail()
                    finally:
                        done.set()

                task = asyncio.create_task(_job())
                if self._m in ("kept", "handled", "awaited", "release", "settle-handled"):
                    app.append(task)
                await done.wait()
                assert task.done()
                if self._m == "handled":
                    task.exception()
                return 1

            async def settle(self, app: list[asyncio.Task[Any]], ctx: HostCtx) -> None:
                if self._m == "awaited":
                    await asyncio.gather(*app)
                elif self._m == "settle-handled":
                    for t in app:
                        try:
                            await t
                        except Exception:
                            pass

            def close(self, app: list[asyncio.Task[Any]], ctx: HostCtx) -> None:
                if self._m == "release":
                    app.clear()

        class _TaskTest(Test[None, str]):
            def __init__(self, m: str) -> None:
                self._m = m

            def info(self) -> TestInfo:
                return TestInfo(id=f"task-{self._m}", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"app": _TaskHost(self._m)}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("save")]

            def act(self, w: World[None], action: str) -> None:
                w.send("app", action)

        # 3 warm trials: seed 1 creates failing task, seeds 2 & 3 are clean.
        reqs: list[tuple[int, Request]] = []
        rid = 1
        for seed in (1, 2, 3):
            reqs.extend(
                [
                    (rid, OpenRequest(seed=seed, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                    (rid + 1, ActRequest(node="main", now_ns=2, action="save")),
                    (rid + 2, TurnRequest(node="main", now_ns=3, timers=True)),
                    (rid + 3, CloseRequest()),
                ]
            )
            rid += 4

        replies = _run_requests(_TaskTest(mode), reqs)
        trial0 = replies[0:4]
        trial1 = replies[4:8]
        trial2 = replies[8:12]

        # Trials 1 & 2 always pass cleanly.
        assert all(r.ok for r in trial1), f"mode={mode} trial 1 failed: {[r.error for r in trial1 if not r.ok]}"
        assert all(r.ok for r in trial2), f"mode={mode} trial 2 failed: {[r.error for r in trial2 if not r.ok]}"

        if mode in ("handled", "settle-handled"):
            assert all(r.ok for r in trial0), f"mode={mode} unexpectedly failed: {[r.error for r in trial0 if not r.ok]}"
        else:
            # Must fail BEFORE close (on act or turn), with assert:background, and close must succeed cleanly!
            act_or_turn_failures = [r for r in (trial0[1], trial0[2]) if not r.ok]
            assert len(act_or_turn_failures) == 1, (
                f"mode={mode}: expected failure on act or turn before close, got "
                f"act.ok={trial0[1].ok} turn.ok={trial0[2].ok} close.ok={trial0[3].ok}"
            )
            failed = act_or_turn_failures[0]
            assert failed.error is not None and failed.error.kind is ErrorKind.ASSERT
            assert failed.failure is not None and failed.failure.name == "background"
            assert trial0[3].ok is True, f"mode={mode} close failed: {trial0[3].error}"

    # Variation: retained failed task with NO settle/turn before close is still caught on close,
    # and a failed task spawned in async close is also caught on close.
    for close_mode in ("no-settle", "in-close"):

        class _CloseTaskHost(Host[list[asyncio.Task[Any]], str, int, None]):
            def __init__(self, m: str) -> None:
                self._m = m

            def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
                return []

            async def act(
                self, app: list[asyncio.Task[Any]], action: str, ctx: HostCtx
            ) -> int:
                if self._m == "no-settle":
                    done = asyncio.Event()

                    async def _job() -> None:
                        try:
                            _fail()
                        finally:
                            done.set()

                    app.append(asyncio.create_task(_job()))
                    await done.wait()
                return 1

            async def close(self, app: list[asyncio.Task[Any]], ctx: HostCtx) -> None:
                if self._m == "in-close":
                    done = asyncio.Event()

                    async def _job() -> None:
                        try:
                            _fail()
                        finally:
                            done.set()

                    app.append(asyncio.create_task(_job()))
                    await done.wait()

        class _CloseTaskTest(Test[None, str]):
            def __init__(self, m: str) -> None:
                self._m = m

            def info(self) -> TestInfo:
                return TestInfo(id=f"close-task-{self._m}", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"app": _CloseTaskHost(self._m)}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("x")]

            def act(self, w: World[None], action: str) -> None:
                w.send("app", action)

        r_close = _run_requests(
            _CloseTaskTest(close_mode),
            [
                (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=2, action="x")),
                (3, CloseRequest()),
            ],
        )
        assert r_close[0].ok is True and r_close[1].ok is True
        assert r_close[2].ok is False and r_close[2].failure is not None
        assert r_close[2].failure.name == "background"

    # Variation: concurrent round spawns TWO retained failed tasks -> settle reports assert:unique-id,
    # and close still succeeds cleanly with zero unretrieved-task warnings.
    class _MultiTaskHost(Host[list[asyncio.Task[Any]], str, int, None]):
        def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
            return []

        async def act(
            self, app: list[asyncio.Task[Any]], action: str, ctx: HostCtx
        ) -> int:
            done = asyncio.Event()

            async def _job() -> None:
                try:
                    expect_eq("unique-id", 1, 2)
                finally:
                    done.set()

            app.append(asyncio.create_task(_job()))
            await done.wait()
            return 1

    class _MultiTaskTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="multi-task", hosts=[], concurrency=2)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _MultiTaskHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("w")]

        def act(self, w: World[None], action: str) -> None:
            w.send("svc", action)

    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    r_multi = _run_requests(
        _MultiTaskTest(),
        [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=2, action="w", schedules=sched2)),
            (3, ActRequest(node="main", now_ns=2, action="w", schedules=sched2)),
            (4, SettleRequest(node="main", now_ns=3)),
            (5, CloseRequest()),
        ],
    )
    assert r_multi[0].ok is True and r_multi[1].ok is True and r_multi[2].ok is True
    assert r_multi[3].ok is False and r_multi[3].failure is not None
    assert r_multi[3].failure.name == "unique-id"
    assert r_multi[4].ok is True


# ---------------------------------------------------------------------------
# 5. Deterministic task/loop error selection, multi-host settle, and sync hook matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("order_name", "labels"),
    [
        ("unmasked-first", ("balance", "tracked")),
        ("masked-first", ("tracked", "balance")),
    ],
)
def test_masked_and_unmasked_task_errors_unmasked_always_wins(
    order_name: str, labels: tuple[str, str], tmp_path: Path
) -> None:
    class _StoreHost(Host[list[asyncio.Task[Any]], str, bool, None]):
        def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
            return []

        async def act(
            self, tasks: list[asyncio.Task[Any]], action: str, ctx: HostCtx
        ) -> bool:
            async def _check(label: str) -> None:
                if label == "tracked":
                    known_bug("tracked")
                expect_eq(label, 0, 1)

            for label in labels:
                task = asyncio.create_task(_check(label))
                tasks.append(task)
                await asyncio.wait([task])
                assert task.done()
            return True

    class _AuditTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id=f"mask-{order_name}", hosts=[], max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"store": _StoreHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("run")]

        def act(self, w: World[None], action: str) -> None:
            w.send("store", action)

    # Repeated in-process runs must ALWAYS select the unmasked assertion.
    for seed in range(1, 16):
        replies = _run_requests(
            _AuditTest(),
            [
                (1, OpenRequest(seed=seed, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=10, action="run")),
                (3, SettleRequest(node="main", now_ns=10)),
                (4, CloseRequest()),
            ],
        )
        assert replies[2].ok is False and replies[2].failure is not None
        assert replies[2].failure.name == "balance"
        assert replies[2].failure.known_bug is False
        assert replies[3].ok is True

    tear_bin = _find_tear_bin()
    if tear_bin is None:
        return

    script = tmp_path / f"mask_{order_name}.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            import asyncio
            from tear_host import Choice, Host, Test, TestInfo, expect_eq, known_bug, serve_tests

            class Store(Host):
                def open(self, ctx):
                    return []

                async def act(self, tasks, action, ctx):
                    async def check(label):
                        if label == "tracked":
                            known_bug("tracked")
                        expect_eq(label, 0, 1)

                    for label in {labels!r}:
                        task = asyncio.create_task(check(label))
                        tasks.append(task)
                        await asyncio.wait([task])
                        assert task.done()
                    return True

            class Audit(Test):
                def info(self):
                    return TestInfo(id="two", hosts=["store"], max_steps=1)

                def hosts(self):
                    return {{"store": Store()}}

                def choices(self, w):
                    return [Choice.exact("run")]

                def act(self, w, action):
                    w.send("store", action)

            serve_tests(Audit())
            """
        ),
        encoding="utf-8",
    )
    batch = _run_tear_cli(
        tear_bin,
        script,
        ["--seed", "1", "--runs", "15", "--keep-going", "--no-shrink", "--masks", "skip", "--json"],
    )
    assert batch.returncode == 1, f"{order_name} batch failed: {batch.stdout}\n{batch.stderr}"
    report = json.loads(batch.stdout)
    assert report["passed"] == 0, f"{order_name} had masked passes: {report}"
    assert report["maskedBugs"] == {}
    assert report["failedRuns"] == 15
    assert [f["origin"]["operator"] for f in report["failures"]] == ["assert:balance"]

    token = report["failures"][0]["replayToken"]
    replay = _run_tear_cli(
        tear_bin,
        script,
        ["--replay", token, "--twice", "--masks", "skip", "--json"],
    )
    assert replay.returncode == 1
    replay_rep = json.loads(replay.stdout)
    assert replay_rep["identical"] is True
    assert replay_rep["reproducedFailure"] is True
    assert replay_rep["failure"]["kind"]["name"] == "balance"


def test_multiple_unmasked_task_errors_select_creation_order_deterministically(
    tmp_path: Path,
) -> None:
    class _SeveralHost(Host[list[asyncio.Task[Any]], str, int, None]):
        def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
            return []

        async def act(
            self, jobs: list[asyncio.Task[Any]], action: str, ctx: HostCtx
        ) -> int:
            async def _reject(label: str) -> None:
                expect_eq(label, 0, 1)

            for label in ("first", "second", "third"):
                jobs.append(asyncio.create_task(_reject(label)))
            await asyncio.wait(jobs)
            return len(jobs)

    class _SeveralTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="several", hosts=[], max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"queue": _SeveralHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("send")]

        def act(self, w: World[None], action: str) -> None:
            w.send("queue", action)

    for seed in range(1, 21):
        replies = _run_requests(
            _SeveralTest(),
            [
                (1, OpenRequest(seed=seed, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                (2, ActRequest(node="main", now_ns=10, action="send")),
                (3, SettleRequest(node="main", now_ns=10)),
                (4, CloseRequest()),
            ],
        )
        assert replies[2].ok is False and replies[2].failure is not None
        assert replies[2].failure.name == "first"
        assert replies[3].ok is True

    tear_bin = _find_tear_bin()
    if tear_bin is None:
        return

    script = tmp_path / "several_tasks.py"
    script.write_text(
        textwrap.dedent(
            """\
            import asyncio
            from tear_host import Choice, Host, Test, TestInfo, expect_eq, serve_tests

            class Queue(Host):
                def open(self, ctx):
                    return []

                async def act(self, jobs, action, ctx):
                    async def reject(label):
                        expect_eq(label, 0, 1)

                    for label in ("first", "second", "third"):
                        jobs.append(asyncio.create_task(reject(label)))
                    await asyncio.wait(jobs)
                    return len(jobs)

            class Trial(Test):
                def info(self):
                    return TestInfo(id="several", hosts=["queue"], max_steps=1)

                def hosts(self):
                    return {"queue": Queue()}

                def choices(self, w):
                    return [Choice.exact("send")]

                def act(self, w, action):
                    w.send("queue", action)

            serve_tests(Trial())
            """
        ),
        encoding="utf-8",
    )
    batch = _run_tear_cli(
        tear_bin,
        script,
        ["--seed", "1", "--runs", "15", "--keep-going", "--no-shrink", "--json"],
    )
    assert batch.returncode == 1
    report = json.loads(batch.stdout)
    operators = {occ["origin"]["operator"] for occ in report["occurrences"]}
    assert operators == {"assert:first"}, f"non-deterministic operators: {operators}"
    token = report["failures"][0]["replayToken"]
    replay = _run_tear_cli(
        tear_bin,
        script,
        ["--replay", token, "--twice", "--json"],
    )
    assert replay.returncode == 1
    replay_rep = json.loads(replay.stdout)
    assert replay_rep["identical"] is True
    assert replay_rep["reproducedFailure"] is True
    assert replay_rep["failure"]["kind"]["name"] == "first"


@pytest.mark.parametrize(
    ("mode", "expect_pass"),
    [
        ("only", True),
        ("first", True),
        ("last", True),
        ("unhandled", False),
    ],
)
def test_multi_host_settle_runs_all_hosts_before_draining_task_errors(
    mode: str, expect_pass: bool
) -> None:
    class _IdleHost(Host[None, str, None, None]):
        def open(self, ctx: HostCtx) -> None:
            return None

        def act(self, app: None, action: str, ctx: HostCtx) -> None:
            return None

    class _QueueHost(Host[list[asyncio.Task[Any]], str, int, None]):
        def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
            return []

        async def act(
            self, jobs: list[asyncio.Task[Any]], action: str, ctx: HostCtx
        ) -> int:
            async def _reject() -> None:
                raise ValueError("expected rejection")

            jobs.append(asyncio.create_task(_reject()))
            await asyncio.wait(jobs)
            return len(jobs)

        async def settle(self, jobs: list[asyncio.Task[Any]], ctx: HostCtx) -> None:
            if jobs and mode != "unhandled":
                replies = await asyncio.gather(*jobs, return_exceptions=True)
                expect_eq("rejections", [str(r) for r in replies], ["expected rejection"])

    class _MultiHostTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id=f"tasks-{mode}", hosts=[], max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            if mode == "last":
                return {"idle": _IdleHost(), "queue": _QueueHost()}
            if mode == "first":
                return {"queue": _QueueHost(), "idle": _IdleHost()}
            return {"queue": _QueueHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("send")]

        def act(self, w: World[None], action: str) -> None:
            w.send("queue", action)

    replies = _run_requests(
        _MultiHostTest(),
        [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=10, action="send")),
            (3, SettleRequest(node="main", now_ns=10)),
            (4, CloseRequest()),
        ],
    )
    assert replies[0].ok is True
    assert replies[1].ok is True
    if expect_pass:
        assert replies[2].ok is True, f"mode={mode} unexpectedly failed settle: {replies[2].error}"
    else:
        assert replies[2].ok is False and replies[2].error is not None
        assert replies[2].error.kind is ErrorKind.DEFECT
        assert "expected rejection" in replies[2].error.message
    assert replies[3].ok is True


@pytest.mark.parametrize("where", ["in-act", "in-settle"])
def test_masked_loop_callback_does_not_hide_unmasked_task_failure(where: str) -> None:
    def _masked_cb() -> None:
        known_bug("tracked")

    class _CbAndTaskHost(Host[dict[str, Any], str, int, None]):
        def open(self, ctx: HostCtx) -> dict[str, Any]:
            return {"tasks": [], "armed": False}

        async def _spawn_both(self, tasks: list[asyncio.Task[Any]]) -> None:
            async def _unmasked() -> None:
                expect_eq("balance", 0, 1)

            asyncio.get_running_loop().call_soon(_masked_cb)
            task = asyncio.create_task(_unmasked())
            tasks.append(task)
            await asyncio.wait([task])

        async def act(
            self, app: dict[str, Any], action: str, ctx: HostCtx
        ) -> int:
            if where == "in-act":
                await self._spawn_both(app["tasks"])
            else:
                app["armed"] = True
            return 1

        async def settle(self, app: dict[str, Any], ctx: HostCtx) -> None:
            if where == "in-settle" and app["armed"]:
                app["armed"] = False
                await self._spawn_both(app["tasks"])

    class _CbAndTaskTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id=f"cb-task-{where}", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _CbAndTaskHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[None], action: str) -> None:
            w.send("svc", action)

    replies = _run_requests(
        _CbAndTaskTest(),
        [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=10, action="go")),
            (3, SettleRequest(node="main", now_ns=10)),
            (4, CloseRequest()),
        ],
    )
    failed_reply = replies[1] if where == "in-act" else replies[2]
    assert failed_reply.ok is False and failed_reply.failure is not None
    assert failed_reply.failure.name == "balance"
    assert failed_reply.failure.known_bug is False
    assert replies[3].ok is True


def _safe_create_task(coro: Any) -> Any:
    try:
        return asyncio.create_task(coro)
    except BaseException:
        coro.close()
        raise


def _safe_gather(coro: Any) -> Any:
    try:
        return asyncio.gather(coro)
    except BaseException:
        coro.close()
        raise


@pytest.mark.parametrize(
    ("mode", "width", "expect_ok"),
    [
        ("plain", 1, True),
        ("plain", 2, True),
        ("runs", 1, True),
        ("runs", 2, True),
        ("lazy", 1, True),
        ("lazy", 2, True),
        ("runs-lazy", 1, True),
        ("runs-lazy", 2, True),
        ("mixed", 1, True),
        ("mixed", 2, True),
        ("same-loop", 1, True),
        ("same-loop", 2, True),
        ("async-task", 1, True),
        ("async-task", 2, True),
        ("async-gather", 1, True),
        ("async-gather", 2, True),
        ("late-task", 1, True),
        ("late-task", 2, False),
        ("late-gather", 1, True),
        ("late-gather", 2, False),
        ("task", 1, False),
        ("task", 2, False),
        ("warm-task", 1, False),
        ("warm-task", 2, False),
        ("loop", 1, False),
        ("loop", 2, False),
        ("gather", 1, False),
        ("gather", 2, False),
    ],
)
def test_sync_and_async_act_matrix_across_widths(
    mode: str, width: int, expect_ok: bool
) -> None:
    async def _one() -> int:
        await asyncio.sleep(0)
        return 1

    class _MatrixHost(Host[list[Any], str, Any, None]):
        if mode.startswith("async") or mode.startswith("warm") or mode == "same-loop":

            async def open(self, ctx: HostCtx) -> list[Any]:
                return [asyncio.get_running_loop(), 0]

        else:

            def open(self, ctx: HostCtx) -> list[Any]:
                if mode == "runs":
                    expect_eq("start", asyncio.run(_one()), 1)
                return [None, 0]

        if mode.startswith("async"):

            async def act(self, app: list[Any], action: str, ctx: HostCtx) -> Any:
                expect_eq("app-loop", app[0] is asyncio.get_running_loop(), True)
                if mode == "async-gather":
                    return (await asyncio.gather(_one()))[0]
                return await asyncio.create_task(_one())

        else:

            def act(self, app: list[Any], action: str, ctx: HostCtx) -> Any:
                app[1] += 1
                if mode == "plain":
                    return 1
                if mode == "runs":
                    return asyncio.run(_one())
                if mode == "lazy":
                    return _one()
                if mode == "runs-lazy":
                    expect_eq("sync", asyncio.run(_one()), 1)
                    return _one()
                if mode == "mixed":
                    return _one() if app[1] == 1 else asyncio.run(_one())
                if mode == "late-task":
                    return _one() if app[1] == 1 else _safe_create_task(_one())
                if mode == "late-gather":
                    return _one() if app[1] == 1 else _safe_gather(_one())
                if mode == "same-loop":
                    fut: asyncio.Future[int] = app[0].create_future()
                    app[0].call_soon(fut.set_result, 1)
                    return fut
                if mode == "gather":
                    return _safe_gather(_one())
                if mode.endswith("task"):
                    return _safe_create_task(_one())
                if mode == "loop":
                    return asyncio.get_running_loop().create_task(_one())
                raise ValueError(mode)

    class _MatrixTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(
                id=f"matrix-{mode}-{width}",
                hosts=[],
                concurrency=2 if width > 1 else None,
                max_steps=1,
            )

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _MatrixHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("save")]

        def act(self, w: World[None], action: str) -> None:
            w.send("svc", action)

    reqs: list[tuple[int, Request]] = [
        (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir=""))
    ]
    if width == 1:
        reqs.append((2, ActRequest(node="main", now_ns=10, action="save")))
        reqs.append((3, SettleRequest(node="main", now_ns=10)))
        reqs.append((4, CloseRequest()))
    else:
        sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
        reqs.append((2, ActRequest(node="main", now_ns=10, action="save", schedules=sched2)))
        reqs.append((3, ActRequest(node="main", now_ns=10, action="save", schedules=sched2)))
        reqs.append((4, SettleRequest(node="main", now_ns=10)))
        reqs.append((5, CloseRequest()))

    replies = _run_requests(_MatrixTest(), reqs)
    assert replies[0].ok is True
    act_replies = replies[1 : 1 + width]
    if expect_ok:
        assert all(r.ok and r.result == 1 for r in act_replies), (
            f"mode={mode} width={width} failed: {[(r.ok, r.result, r.error) for r in replies]}"
        )
        assert replies[-2].ok is True
    else:
        assert all(not r.ok for r in act_replies), (
            f"mode={mode} width={width} unexpectedly passed: {act_replies}"
        )
        for r in act_replies:
            assert r.error is not None
            assert r.error.kind is ErrorKind.DEFECT, f"mode={mode} wrong kind: {r.error}"
            assert "async def" in r.error.message, f"mode={mode} missing guidance: {r.error.message}"
    assert replies[-1].ok is True


@pytest.mark.parametrize("phase", ["open", "act", "round", "settle", "close"])
@pytest.mark.parametrize(
    ("mode", "expect_ok"),
    [
        ("plain", True),
        ("runs", True),
        ("lazy", True),
        ("task", False),
    ],
)
def test_lifecycle_phases_sync_hook_matrix(
    phase: str, mode: str, expect_ok: bool
) -> None:
    async def _finish(value: Any) -> Any:
        await asyncio.sleep(0)
        return value

    def _sync(value: Any) -> Any:
        if mode == "task":
            return _safe_create_task(_finish(value))
        if mode == "runs":
            return asyncio.run(_finish(value))
        if mode == "lazy":
            return _finish(value)
        return value

    class _PhaseHost(Host[list[int], str, Any, None]):
        def open(self, ctx: HostCtx) -> Any:
            return _sync([]) if phase == "open" else []

        def act(self, app: list[int], action: str, ctx: HostCtx) -> Any:
            return _sync(1) if phase == "act" else 1

        def round(self, app: list[int], actions: list[str], ctx: HostCtx) -> Any:
            return _sync([1] * len(actions))

        def settle(self, app: list[int], ctx: HostCtx) -> Any:
            if phase == "settle":
                return _sync(None)
            return None

        def close(self, app: list[int], ctx: HostCtx) -> Any:
            if phase == "close":
                return _sync(None)
            return None

    class _PhaseTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(
                id=f"phase-{phase}-{mode}",
                hosts=[],
                concurrency=2 if phase == "round" else None,
                max_steps=1,
            )

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _PhaseHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("write")]

        def act(self, w: World[None], action: str) -> None:
            w.send("svc", action)

    if phase == "round":
        sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
        reqs: list[tuple[int, Request]] = [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=10, action="write", schedules=sched2)),
            (3, ActRequest(node="main", now_ns=10, action="write", schedules=sched2)),
            (4, SettleRequest(node="main", now_ns=10)),
            (5, CloseRequest()),
        ]
    else:
        reqs = [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=10, action="write")),
            (3, SettleRequest(node="main", now_ns=10)),
            (4, CloseRequest()),
        ]

    replies = _run_requests(_PhaseTest(), reqs)
    if expect_ok:
        assert all(r.ok for r in replies), (
            f"phase={phase} mode={mode} failed: {[(r.id, r.error) for r in replies if not r.ok]}"
        )
    else:
        if phase in ("open", "settle"):
            target = replies[0]
        elif phase == "act":
            target = replies[1]
        elif phase == "round":
            target = replies[1]
        else:
            target = replies[-1]
        assert target.ok is False and target.error is not None
        assert target.error.kind is ErrorKind.DEFECT, (
            f"phase={phase} mode={mode} wrong kind (must be DEFECT, not NO_QUIET): {target.error}"
        )
        assert "async def" in target.error.message, (
            f"phase={phase} mode={mode} missing guidance: {target.error.message}"
        )


def test_round_masked_bug_does_not_hide_unmasked_failure(tmp_path: Path) -> None:
    # 1. Direct helper checks (both slot orders + deterministic masked-only fallback).
    for masked_slot in (0, 1):
        def _threaded_work(_app: None, idx: int, slot: int = masked_slot) -> int:
            if idx == slot:
                known_bug("duplicate")
            expect_eq("balance", 0, 1)
            return idx

        with pytest.raises(AssertionError) as exc_info:
            threaded_round(None, [0, 1], _threaded_work, barrier=True)
        assert getattr(exc_info.value, "name", None) == "balance"

        async def _check_async(slot: int = masked_slot) -> None:
            async def _async_work(_app: None, idx: int) -> int:
                await asyncio.sleep(0)
                if idx == slot:
                    known_bug("duplicate")
                expect_eq("balance", 0, 1)
                return idx

            with pytest.raises(AssertionError) as async_exc:
                await async_round(None, [0, 1], _async_work)
            assert getattr(async_exc.value, "name", None) == "balance"

        asyncio.run(_check_async())

    # Deterministic masked-only fallback keeps slot 0.
    def _all_masked(_app: None, idx: int) -> int:
        known_bug(f"dup-{idx}")

    with pytest.raises(AssertionError) as masked_exc:
        threaded_round(None, [0, 1], _all_masked, barrier=True)
    assert getattr(masked_exc.value, "name", None) == "dup-0"

    # 2. In-process protocol checks across async def act, sync def returning coro, and threaded_round.
    for mode in ("async", "lazy", "threaded"):
        for masked_slot in (0, 1):
            async def _apply_async(idx: int, slot: int = masked_slot) -> int:
                await asyncio.sleep(0)
                if idx == slot:
                    known_bug("duplicate")
                expect_eq("balance", 0, 1)
                return idx

            def _apply_sync(idx: int, slot: int = masked_slot) -> int:
                if idx == slot:
                    known_bug("duplicate")
                expect_eq("balance", 0, 1)
                return idx

            class _RoundHost(Host[list[int], str, int, None]):
                def open(self, ctx: HostCtx) -> list[int]:
                    return []

                if mode == "async":

                    async def act(
                        self, app: list[int], action: str, ctx: HostCtx
                    ) -> int:
                        idx = len(app)
                        app.append(idx)
                        return await _apply_async(idx)

                elif mode == "lazy":

                    def act(self, app: list[int], action: str, ctx: HostCtx) -> Any:
                        idx = len(app)
                        app.append(idx)
                        return _apply_async(idx)

                else:

                    def act(self, app: list[int], action: str, ctx: HostCtx) -> int:
                        return _apply_sync(0)

                    def round(
                        self, app: list[int], actions: list[str], ctx: HostCtx
                    ) -> list[int]:
                        return threaded_round(
                            app,
                            list(range(len(actions))),
                            lambda _a, idx: _apply_sync(idx),
                            barrier=True,
                        )

            class _RoundTest(Test[None, str]):
                def info(self) -> TestInfo:
                    return TestInfo(
                        id=f"round-{mode}-{masked_slot}",
                        hosts=[],
                        concurrency=2,
                        max_steps=1,
                    )

                def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                    return {"app": _RoundHost()}

                def choices(self, w: World[None]) -> list[Choice[str]]:
                    return [Choice.exact("transfer")]

                def act(self, w: World[None], action: str) -> None:
                    w.send("app", action)

            sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
            replies = _run_requests(
                _RoundTest(),
                [
                    (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                    (2, ActRequest(node="main", now_ns=10, action="transfer", schedules=sched2)),
                    (3, ActRequest(node="main", now_ns=10, action="transfer", schedules=sched2)),
                    (4, CloseRequest()),
                ],
            )
            assert replies[0].ok is True
            for r in (replies[1], replies[2]):
                assert r.ok is False and r.failure is not None, (
                    f"mode={mode} slot={masked_slot}: expected failure, got {r}"
                )
                assert r.failure.name == "balance", (
                    f"mode={mode} slot={masked_slot}: masked bug hid balance: {r.failure}"
                )
                assert r.failure.known_bug is False
            assert replies[3].ok is True

    # 3. End-to-end with tear CLI under --masks skip and --replay --twice.
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        return

    script = tmp_path / "round_priority_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import asyncio
            import sys
            from tear_host import (
                Choice,
                Host,
                Test,
                TestInfo,
                expect_eq,
                known_bug,
                serve_tests,
                threaded_round,
            )

            mode = sys.argv[1]
            masked_slot = int(sys.argv[2])


            async def apply_async(idx):
                await asyncio.sleep(0)
                if idx == masked_slot:
                    known_bug("duplicate")
                expect_eq("balance", 0, 1)
                return idx


            def apply_sync(idx):
                if idx == masked_slot:
                    known_bug("duplicate")
                expect_eq("balance", 0, 1)
                return idx


            class Ledger(Host):
                def open(self, ctx):
                    return []

                if mode == "async":
                    async def act(self, jobs, action, ctx):
                        idx = len(jobs)
                        jobs.append(idx)
                        return await apply_async(idx)
                elif mode == "lazy":
                    def act(self, jobs, action, ctx):
                        idx = len(jobs)
                        jobs.append(idx)
                        return apply_async(idx)
                else:
                    def act(self, jobs, action, ctx):
                        return apply_sync(0)

                    def round(self, jobs, actions, ctx):
                        return threaded_round(
                            jobs,
                            list(range(len(actions))),
                            lambda _a, idx: apply_sync(idx),
                            barrier=True,
                        )


            class Trial(Test):
                def info(self):
                    return TestInfo(id="ledger", hosts=["app"], concurrency=2, max_steps=1)

                def hosts(self):
                    return {"app": Ledger()}

                def choices(self, w):
                    return [Choice.exact("transfer")]

                def act(self, w, action):
                    w.send("app", action)


            serve_tests(Trial())
            """
        ),
        encoding="utf-8",
    )

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )

    for mode in ("async", "lazy", "threaded"):
        for masked_slot in (0, 1):
            host_cmd = f"{sys.executable} {script} {mode} {masked_slot}"
            run = subprocess.run(
                [
                    str(tear_bin),
                    "test",
                    "--host",
                    host_cmd,
                    "--concurrency",
                    "2",
                    "--runs",
                    "1",
                    "--masks",
                    "skip",
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert run.returncode == 1, (
                f"mode={mode} slot={masked_slot} passed under --masks skip: {run.stdout}\n{run.stderr}"
            )
            report = json.loads(run.stdout)
            assert report["failure"]["origin"]["operator"] == "assert:balance", (
                f"mode={mode} slot={masked_slot}: {report['failure']}"
            )
            token = report["failure"]["replayToken"]
            replay = subprocess.run(
                [
                    str(tear_bin),
                    "test",
                    "--host",
                    host_cmd,
                    "--concurrency",
                    "2",
                    "--replay",
                    token,
                    "--twice",
                    "--masks",
                    "skip",
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert replay.returncode == 1, (
                f"mode={mode} slot={masked_slot} replay failed: {replay.stdout}\n{replay.stderr}"
            )
            replay_report = json.loads(replay.stdout)
            assert replay_report["identical"] is True
            assert replay_report["failure"]["origin"]["operator"] == "assert:balance"


def test_direct_masked_bug_does_not_hide_background_or_callback_failure(
    tmp_path: Path,
) -> None:
    modes = (
        "plain",
        "two-jobs",
        "two-jobs-masked-first",
        "act",
        "callback",
        "settle",
        "sync-settle",
        "open-callback",
    )

    def _check_label(label: str) -> None:
        if label == "duplicate":
            known_bug("duplicate")
        expect_eq(label, 0, 1)

    async def _job(label: str) -> None:
        _check_label(label)

    # 1. In-process protocol checks for every mode.
    for mode in modes:

        class _PriorityHost(Host[list[asyncio.Task[Any]], str, int, None]):
            if mode == "open-callback":

                async def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
                    asyncio.get_running_loop().call_soon(_check_label, "balance")
                    await asyncio.sleep(0)
                    known_bug("duplicate")

            else:

                def open(self, ctx: HostCtx) -> list[asyncio.Task[Any]]:
                    return []

            async def act(
                self, jobs: list[asyncio.Task[Any]], action: str, ctx: HostCtx
            ) -> int:
                if mode == "callback":
                    asyncio.get_running_loop().call_soon(_check_label, "balance")
                    await asyncio.sleep(0)
                elif mode == "two-jobs-masked-first":
                    jobs.append(asyncio.create_task(_job("duplicate")))
                    jobs.append(asyncio.create_task(_job("balance")))
                    await asyncio.wait(jobs)
                else:
                    jobs.append(asyncio.create_task(_job("balance")))
                    await asyncio.wait(jobs)
                if mode in ("act", "callback"):
                    known_bug("duplicate")
                if mode == "two-jobs":
                    jobs.append(asyncio.create_task(_job("duplicate")))
                    await asyncio.wait(jobs)
                return 1

            if mode == "sync-settle":

                def settle(self, jobs: list[asyncio.Task[Any]], ctx: HostCtx) -> None:
                    if jobs:
                        known_bug("duplicate")

            else:

                async def settle(
                    self, jobs: list[asyncio.Task[Any]], ctx: HostCtx
                ) -> None:
                    if jobs and mode == "settle":
                        known_bug("duplicate")

        class _PriorityTest(Test[None, str]):
            def info(self) -> TestInfo:
                return TestInfo(id=f"priority-{mode}", hosts=[], max_steps=1)

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"app": _PriorityHost()}

            def choices(self, w: World[None]) -> list[Choice[str]]:
                return [Choice.exact("transfer")]

            def act(self, w: World[None], action: str) -> None:
                w.send("app", action)

        if mode == "open-callback":
            replies = _run_requests(
                _PriorityTest(),
                [(1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir=""))],
            )
            failed = replies[0]
        else:
            replies = _run_requests(
                _PriorityTest(),
                [
                    (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
                    (2, ActRequest(node="main", now_ns=10, action="transfer")),
                    (3, SettleRequest(node="main", now_ns=10)),
                    (4, CloseRequest()),
                ],
            )
            assert replies[0].ok is True
            assert replies[3].ok is True, f"mode={mode} leaked error into close: {replies[3].error}"
            failed = replies[1] if mode in ("act", "callback") else replies[2]

        assert failed.ok is False and failed.failure is not None, (
            f"mode={mode}: expected failure, got {failed}"
        )
        assert failed.failure.name == "balance", (
            f"mode={mode}: masked bug hid balance: {failed.failure}"
        )
        assert failed.failure.known_bug is False

    # 2. Multi-host settle: host 1 raises known_bug while host 2 raises unmasked error.
    class _MaskedSettleHost(Host[dict[str, bool], str, int, None]):
        def open(self, ctx: HostCtx) -> dict[str, bool]:
            return {"armed": False}

        def act(self, app: dict[str, bool], action: str, ctx: HostCtx) -> int:
            app["armed"] = True
            return 1

        def settle(self, app: dict[str, bool], ctx: HostCtx) -> None:
            if app["armed"]:
                known_bug("duplicate")

    class _UnmaskedSettleHost(Host[dict[str, bool], str, int, None]):
        def open(self, ctx: HostCtx) -> dict[str, bool]:
            return {"armed": False}

        def act(self, app: dict[str, bool], action: str, ctx: HostCtx) -> int:
            app["armed"] = True
            return 1

        def settle(self, app: dict[str, bool], ctx: HostCtx) -> None:
            if app["armed"]:
                expect_eq("balance", 0, 1)

    class _MultiSettleTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="multi-settle", hosts=[], max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"first": _MaskedSettleHost(), "second": _UnmaskedSettleHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[None], action: str) -> None:
            w.send("first", action)
            w.send("second", action)

    ms_replies = _run_requests(
        _MultiSettleTest(),
        [
            (1, OpenRequest(seed=1, now_ns=0, nodes=["main"], urls={}, data_dir="")),
            (2, ActRequest(node="main", now_ns=10, action="go")),
            (3, SettleRequest(node="main", now_ns=10)),
            (4, CloseRequest()),
        ],
    )
    assert ms_replies[0].ok is True and ms_replies[1].ok is True
    assert ms_replies[2].ok is False and ms_replies[2].failure is not None
    assert ms_replies[2].failure.name == "balance"
    assert ms_replies[2].failure.known_bug is False
    assert ms_replies[3].ok is True

    # 3. End-to-end with tear CLI under --masks skip and --replay --twice.
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        return

    script = tmp_path / "priority_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import asyncio
            import sys
            from tear_host import Choice, Host, Test, TestInfo, expect_eq, known_bug, serve_tests

            mode = sys.argv[1]


            def check(label):
                if label == "duplicate":
                    known_bug("duplicate")
                expect_eq(label, 0, 1)


            async def job(label):
                check(label)


            class Ledger(Host):
                if mode == "open-callback":
                    async def open(self, ctx):
                        asyncio.get_running_loop().call_soon(check, "balance")
                        await asyncio.sleep(0)
                        known_bug("duplicate")
                else:
                    def open(self, ctx):
                        return []

                async def act(self, jobs, action, ctx):
                    if mode == "callback":
                        asyncio.get_running_loop().call_soon(check, "balance")
                        await asyncio.sleep(0)
                    elif mode == "two-jobs-masked-first":
                        jobs.append(asyncio.create_task(job("duplicate")))
                        jobs.append(asyncio.create_task(job("balance")))
                        await asyncio.wait(jobs)
                    else:
                        jobs.append(asyncio.create_task(job("balance")))
                        await asyncio.wait(jobs)
                    if mode in ("act", "callback"):
                        known_bug("duplicate")
                    if mode == "two-jobs":
                        jobs.append(asyncio.create_task(job("duplicate")))
                        await asyncio.wait(jobs)
                    return 1

                if mode == "sync-settle":
                    def settle(self, jobs, ctx):
                        if jobs:
                            known_bug("duplicate")
                else:
                    async def settle(self, jobs, ctx):
                        if jobs and mode == "settle":
                            known_bug("duplicate")


            class Trial(Test):
                def info(self):
                    return TestInfo(id="ledger", hosts=["app"], max_steps=1)

                def hosts(self):
                    return {"app": Ledger()}

                def choices(self, w):
                    return [Choice.exact("transfer")]

                def act(self, w, action):
                    w.send("app", action)


            serve_tests(Trial())
            """
        ),
        encoding="utf-8",
    )

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )

    for mode in modes:
        host_cmd = f"{sys.executable} {script} {mode}"
        run = subprocess.run(
            [
                str(tear_bin),
                "test",
                "--host",
                host_cmd,
                "--runs",
                "1",
                "--masks",
                "skip",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 1, (
            f"mode={mode} passed under --masks skip: {run.stdout}\n{run.stderr}"
        )
        report = json.loads(run.stdout)
        assert report["failure"]["origin"]["operator"] == "assert:balance", (
            f"mode={mode}: {report['failure']}"
        )
        token = report["failure"]["replayToken"]
        replay = subprocess.run(
            [
                str(tear_bin),
                "test",
                "--host",
                host_cmd,
                "--replay",
                token,
                "--twice",
                "--masks",
                "skip",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert replay.returncode == 1, (
            f"mode={mode} replay failed: {replay.stdout}\n{replay.stderr}"
        )
        replay_report = json.loads(replay.stdout)
        assert replay_report["reproducedFailure"] is True
        assert replay_report["divergence"] is None
        if mode != "open-callback":
            assert replay_report["identical"] is True
        assert replay_report["failure"]["origin"]["operator"] == "assert:balance"

