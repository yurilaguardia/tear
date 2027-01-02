"""Protocol v4 serve loop, dial-in transport, and end-to-end `tear` CLI tests."""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tear_host import (
    UNSET,
    ActRequest,
    CheckRequest,
    Choice,
    ChoicesRequest,
    CloseRequest,
    CoverRequirement,
    DescribeRequest,
    EnvCommand,
    ErrorKind,
    EvictRequest,
    FrameReassembler,
    Host,
    HostCtx,
    HostError,
    HostRng,
    JsonValue,
    Label,
    Limits,
    OpenCall,
    OpenRequest,
    ProtocolError,
    ReplaySchedule,
    Reply,
    ReplyRequest,
    Request,
    Sent,
    ServiceReplyCommand,
    SettleRequest,
    StepSchedules,
    Test,
    TestFailure,
    TestInfo,
    TurnRequest,
    World,
    assert_that,
    decode_choices_result,
    decode_describe_result,
    decode_hello,
    decode_reassembled_reply,
    decode_reply,
    dial,
    encode_request,
    expect_eq,
    g,
    known_bug,
    serve_tests_streams,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_requests(
    tests: Test[Any, Any] | Sequence[Test[Any, Any]],
    requests: Sequence[tuple[int, Request]],
    *,
    chunked: bool = True,
    limits: Limits | None = None,
) -> list[Reply]:
    inp = io.BytesIO(b"".join(encode_request(req_id, req) for req_id, req in requests))
    out = io.BytesIO()
    serve_tests_streams(tests, inp, out, chunked=chunked, limits=limits)
    lim = limits if limits is not None else Limits()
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


def _open_req(
    *,
    test: str | None = None,
    bug: str | None = None,
    nodes: list[str] | None = None,
    urls: dict[str, str] | None = None,
    seed: int = 42,
    now_ns: int = 1_000,
) -> OpenRequest:
    return OpenRequest(
        seed=seed,
        now_ns=now_ns,
        nodes=["main"] if nodes is None else nodes,
        urls={} if urls is None else urls,
        data_dir="",
        bug=bug,
        test=test,
    )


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
# Sample Counter Host & Test
# ---------------------------------------------------------------------------


class _CounterApp:
    def __init__(self, ctx: HostCtx) -> None:
        self.ctx = ctx
        self.total = 0
        self.closed = False
        self.timer_ns: int | None = None

    def apply(self, action: dict[str, Any]) -> dict[str, Any]:
        op = action["op"]
        if op == "add":
            n = int(action["n"])
            if self.ctx.bug == "overflow" and self.total + n > 5:
                self.total = 0
            else:
                self.total += n
            return {"total": self.total}
        if op == "reset":
            self.total = 0
            return {"total": 0}
        if op == "arm":
            self.timer_ns = int(action["at"])
            return {"armed": self.timer_ns}
        raise ValueError(f"unknown op {op!r}")


class _CounterHost(Host[_CounterApp, dict[str, Any], dict[str, Any], dict[str, int]]):
    def __init__(self) -> None:
        self.last_app: _CounterApp | None = None

    def open(self, ctx: HostCtx) -> _CounterApp:
        app = _CounterApp(ctx)
        self.last_app = app
        return app

    def act(
        self, app: _CounterApp, action: dict[str, Any], ctx: HostCtx
    ) -> dict[str, Any]:
        return app.apply(action)

    def observe(self, app: _CounterApp, ctx: HostCtx) -> dict[str, int]:
        return {"total": app.total}

    def next_timer_ns(self, app: _CounterApp) -> int | None:
        return app.timer_ns

    def close(self, app: _CounterApp, ctx: HostCtx) -> None:
        app.closed = True


class _CounterTest(Test[dict[str, int], dict[str, Any]]):
    def __init__(self, *, concurrency: int | None = None) -> None:
        self.counter_host = _CounterHost()
        self._concurrency = concurrency
        self.seen_replies: list[tuple[Sent, JsonValue]] = []

    def info(self) -> TestInfo:
        return TestInfo(
            id="counter",
            description="counter model test",
            hosts=[],  # Populated automatically from hosts()
            max_steps=16,
            bug="overflow",
            services=["llm"],
            concurrency=self._concurrency,
            cover=[CoverRequirement(label="positive", min_percent=10.0)],
        )

    def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
        return {"app": self.counter_host}

    def state(self) -> dict[str, int]:
        return {"total": 0}

    def choices(self, w: World[dict[str, int]]) -> list[Choice[dict[str, Any]]]:
        return [
            Choice.generated(
                "add",
                g.object({"op": g.const("add"), "n": g.int(1, 3)}),
                weight=2,
            ),
            Choice.exact({"op": "reset"}),
        ]

    def act(self, w: World[dict[str, int]], action: dict[str, Any]) -> None:
        op = action["op"]
        if op == "add":
            w.state["total"] += int(action["n"])
            w.emit("added", {"n": action["n"]})
            w.send("app", action)
        elif op == "reset":
            w.state["total"] = 0
            w.emit("reset")
            w.send("app", action)
        elif op == "arm":
            w.send("app", action)
        elif op == "env_advance":
            w.env.advance(50)
            w.env.hold("a>b")
            w.env.release("a>b")
            w.env.cut("a>b")
            w.env.restart("peer")
            w.env.evict("n2")
        elif op == "reply_llm":
            w.reply_service("llm", "call-1", {"text": "hi"})
        elif op == "plain_assert":
            assert False, "plain boom"  # noqa: B011, PT015
        elif op == "known_bug":
            known_bug("kb-1", issue="BUG-1")
        elif op == "crash":
            raise RuntimeError("unexpected boom")

    def reply(self, w: World[dict[str, int]], sent: Sent, reply: JsonValue) -> None:
        self.seen_replies.append((sent, reply))
        if sent.action == {"op": "reset"}:
            expect_eq("reset-zero", reply, {"total": 0})

    def check(self, w: World[dict[str, int]]) -> None:
        app: _CounterApp = w.app("app")
        expect_eq("total-agrees", app.total, w.state["total"])
        w.collect("boot" if w.step == 0 else "step")
        w.collect("boot" if w.step == 0 else "step")  # duplicate ignored
        if app.total > 0:
            w.collect("positive")
            w.collect("nonzero", category="buckets")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_host_rng_matches_splitmix64_deterministically() -> None:
    r1 = HostRng(123456789)
    r2 = HostRng(123456789)
    seq1 = [r1.next_u64() for _ in range(10)]
    seq2 = [r2.next_u64() for _ in range(10)]
    assert seq1 == seq2
    assert len(set(seq1)) == 10
    assert r1.next_range(0) == 0
    assert r1.next_range(1) == 0
    vals = [r1.next_range(7) for _ in range(50)]
    assert all(0 <= v < 7 for v in vals)


def test_full_protocol_lifecycle() -> None:
    t = _CounterTest()
    replies = _run_requests(
        t,
        [
            (1, DescribeRequest()),
            (2, _open_req(urls={"llm": "http://127.0.0.1:9000"})),
            (
                3,
                ChoicesRequest(
                    now_ns=1_000,
                    calls=[
                        OpenCall(
                            id="call-1",
                            service="llm",
                            method="POST",
                            path="/v1/chat",
                            headers={"content-type": "application/json"},
                            body={"prompt": "hi"},
                            started=True,
                        )
                    ],
                ),
            ),
            (4, ActRequest(node="main", now_ns=1_100, action={"op": "add", "n": 3})),
            (5, SettleRequest(node="main", now_ns=1_100)),
            (6, ReplyRequest(node="main", now_ns=1_100, calls=[])),
            (7, CheckRequest(now_ns=1_100, calls=[])),
            (8, ActRequest(node="main", now_ns=1_200, action={"op": "arm", "at": 5_000})),
            (9, TurnRequest(node="main", now_ns=5_000, timers=True)),
            (10, ActRequest(node="main", now_ns=5_100, action={"op": "env_advance"})),
            (11, ActRequest(node="main", now_ns=5_200, action={"op": "reply_llm"})),
            (12, EvictRequest(node="main", now_ns=5_200)),
            (13, CloseRequest()),
        ],
    )
    assert len(replies) == 13

    # 1: describe
    desc = decode_describe_result(replies[0].result)
    assert len(desc.tests) == 1
    assert desc.tests[0].id == "counter"
    assert desc.tests[0].hosts == ["app"]
    assert desc.tests[0].cover == [CoverRequirement("positive", 10.0)]

    # 2: open (includes boot check labels & initial state)
    assert replies[1].ok is True
    assert replies[1].state == {"total": 0}
    assert replies[1].labels == [Label(tag="boot", category=None)]

    # 3: choices (also verify OpenCall propagation)
    choices_res = decode_choices_result(replies[2].result)
    assert len(choices_res.choices) == 2

    # 4: act add
    assert replies[3].ok is True
    assert replies[3].result == {"total": 3}
    assert replies[3].state == {"total": 3}
    assert len(replies[3].events) == 1
    assert replies[3].events[0].name == "added"
    assert replies[3].events[0].data == {"n": 3}

    # 5: settle returns snapshot
    assert replies[4].ok is True
    assert replies[4].result == {"total": 3}

    # 6: reply hook saw send #1
    assert replies[5].ok is True
    assert len(t.seen_replies) == 1
    sent, rep = t.seen_replies[0]
    assert sent.id == "app#1"
    assert sent.step == 1
    assert sent.host == "app"
    assert rep == {"total": 3}

    # 7: check emits labels (default events + custom category)
    assert replies[6].ok is True
    assert replies[6].labels == [
        Label(tag="step", category=None),
        Label(tag="positive", category=None),
        Label(tag="nonzero", category="buckets"),
    ]

    # 8: arm timer reports next_timer_ns and timers map
    assert replies[7].ok is True
    assert replies[7].next_timer_ns == 5_000
    assert replies[7].timers == {"main": 5_000}

    # 9: turn succeeds
    assert replies[8].ok is True

    # 10: env commands
    assert replies[9].ok is True
    assert replies[9].commands == [
        EnvCommand({"kind": "advance", "by": {"ms": 50}}),
        EnvCommand({"kind": "hold", "link": "a>b"}),
        EnvCommand({"kind": "release", "link": "a>b"}),
        EnvCommand({"kind": "cut", "between": ["a", "b"]}),
        EnvCommand({"kind": "restart", "host": "peer"}),
        EnvCommand({"kind": "evict", "node": "n2"}),
    ]

    # 11: serviceReply command
    assert replies[10].ok is True
    assert replies[10].commands == [
        ServiceReplyCommand(service="llm", call="call-1", part={"text": "hi"})
    ]

    # 12: evict rejected on single-node host
    assert replies[11].ok is False
    assert replies[11].error is not None
    assert replies[11].error.kind is ErrorKind.PROTOCOL

    # 13: close cleans up app
    assert replies[12].ok is True
    assert t.counter_host.last_app is not None
    assert t.counter_host.last_app.closed is True


def test_stateless_test_omits_state_and_overridden_none_state_serializes_null() -> None:
    class _NoopHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    class _StatelessTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="stateless", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _NoopHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("ping")]

        def act(self, w: World[None], action: str) -> None:
            w.send("h", action)

    class _ExplicitNullStateTest(_StatelessTest):
        def info(self) -> TestInfo:
            return TestInfo(id="nullable", hosts=[])

        def state(self) -> None:
            return None

    r_stateless = _run_requests(_StatelessTest(), [(1, _open_req()), (2, CloseRequest())])
    assert r_stateless[0].ok is True
    assert r_stateless[0].state is UNSET

    r_nullable = _run_requests(
        _ExplicitNullStateTest(), [(1, _open_req()), (2, CloseRequest())]
    )
    assert r_nullable[0].ok is True
    assert r_nullable[0].state is None


def test_error_mapping_and_planted_bug_detection() -> None:
    t = _CounterTest()
    replies = _run_requests(
        t,
        [
            # Before open -> NOT_OPEN
            (1, ChoicesRequest(now_ns=100, calls=[])),
            # Open with 2 nodes -> UNKNOWN_NODE
            (2, _open_req(nodes=["a", "b"])),
            # Open with unknown test name -> PROTOCOL
            (3, _open_req(test="missing")),
            # Open with planted bug
            (4, _open_req(bug="overflow")),
            # Second open while already open -> PROTOCOL
            (5, _open_req()),
            # Wrong node -> UNKNOWN_NODE
            (6, SettleRequest(node="wrong", now_ns=1_000)),
            # Plain AssertionError -> ASSERT
            (7, ActRequest(node="main", now_ns=1_100, action={"op": "plain_assert"})),
            # Known bug -> ASSERT with known_bug=True and issue
            (8, ActRequest(node="main", now_ns=1_200, action={"op": "known_bug"})),
            # Unhandled RuntimeError -> DEFECT with traceback stack
            (9, ActRequest(node="main", now_ns=1_300, action={"op": "crash"})),
            # Trigger overflow bug: 4 + 3 = 7 > 5 -> app resets to 0 while state is 7
            (10, ActRequest(node="main", now_ns=1_400, action={"op": "add", "n": 4})),
            (11, ActRequest(node="main", now_ns=1_500, action={"op": "add", "n": 3})),
            (12, CheckRequest(now_ns=1_500, calls=[])),
            (13, CloseRequest()),
        ],
    )
    assert replies[0].error is not None and replies[0].error.kind is ErrorKind.NOT_OPEN
    assert replies[1].error is not None and replies[1].error.kind is ErrorKind.UNKNOWN_NODE
    assert replies[2].error is not None and replies[2].error.kind is ErrorKind.PROTOCOL
    assert replies[3].ok is True
    assert replies[4].error is not None and replies[4].error.kind is ErrorKind.PROTOCOL
    assert replies[5].error is not None and replies[5].error.kind is ErrorKind.UNKNOWN_NODE

    assert replies[6].error is not None
    assert replies[6].error.kind is ErrorKind.ASSERT
    assert replies[6].failure is not None
    assert replies[6].failure.name == "assert"
    assert "plain boom" in replies[6].failure.message
    assert replies[6].error.stack is not None

    assert replies[7].error is not None
    assert replies[7].error.kind is ErrorKind.ASSERT
    assert replies[7].failure is not None
    assert replies[7].failure.known_bug is True
    assert replies[7].failure.issue == "BUG-1"

    assert replies[8].error is not None
    assert replies[8].error.kind is ErrorKind.DEFECT
    assert "unexpected boom" in replies[8].error.message
    assert replies[8].error.stack is not None

    # Bug caught on check!
    assert replies[11].ok is False
    assert replies[11].error is not None
    assert replies[11].error.kind is ErrorKind.ASSERT
    assert replies[11].failure is not None
    assert replies[11].failure.name == "total-agrees"
    assert replies[11].failure.observed == 0
    assert replies[11].failure.expected == 7


def test_command_order_collect_guard_and_settle_errors() -> None:
    class _WeirdHost(Host[dict[str, str | None], str, str, None]):
        def open(self, ctx: HostCtx) -> dict[str, str | None]:
            return {"fail_settle": ctx.bug}

        def act(self, app: dict[str, str | None], action: str, ctx: HostCtx) -> str:
            return action

        def settle(self, app: dict[str, str | None], ctx: HostCtx) -> None:
            if app["fail_settle"] == "hang":
                raise TimeoutError("did not settle")
            if app["fail_settle"] == "time":
                raise HostError.unhooked_time("system clock read")

    class _WeirdTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(
                id="weird", hosts=[], services=["svc"], concurrency=2, bug="hang"
            )

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _WeirdHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("ok")]

        def act(self, w: World[None], action: str) -> None:
            if action == "send_after_env":
                w.env.advance(10)
                w.send("h", "x")
            elif action == "send_after_service":
                w.reply_service("svc", "c1", {"ok": True})
                w.send("h", "x")
            elif action == "collect_in_act":
                w.collect("illegal")
            elif action == "send_in_mix":
                w.send("h", "x")
            elif action == "env_in_mix":
                w.env.advance(1)

    t = _WeirdTest()
    # Boot settle non-HostError becomes NO_QUIET; explicit HostError keeps its kind!
    r_boot_hang = _run_requests(t, [(1, _open_req(bug="hang"))])
    assert r_boot_hang[0].ok is False
    assert r_boot_hang[0].error is not None
    assert r_boot_hang[0].error.kind is ErrorKind.NO_QUIET
    assert "did not settle" in r_boot_hang[0].error.message

    r_boot_time = _run_requests(t, [(1, _open_req(bug="time"))])
    assert r_boot_time[0].ok is False
    assert r_boot_time[0].error is not None
    assert r_boot_time[0].error.kind is ErrorKind.UNHOOKED_TIME
    assert "system clock read" in r_boot_time[0].error.message

    # Command order & collect outside check
    sched_2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    replies = _run_requests(
        t,
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="send_after_env")),
            (3, ActRequest(node="main", now_ns=1_000, action="send_after_service")),
            (4, ActRequest(node="main", now_ns=1_000, action="collect_in_act")),
            # Concurrent round mixing send + env -> DEFECT
            (5, ActRequest(node="main", now_ns=1_000, action="send_in_mix", schedules=sched_2)),
            (6, ActRequest(node="main", now_ns=1_000, action="env_in_mix", schedules=sched_2)),
            # Incomplete round interrupted by check -> PROTOCOL
            (7, ActRequest(node="main", now_ns=1_000, action="send_in_mix", schedules=sched_2)),
            (8, CheckRequest(now_ns=1_000, calls=[])),
            (9, CloseRequest()),
        ],
    )
    assert replies[1].error is not None and replies[1].error.kind is ErrorKind.DEFECT
    assert "environment change" in replies[1].error.message
    assert replies[2].error is not None and replies[2].error.kind is ErrorKind.DEFECT
    assert "replying to a service" in replies[2].error.message
    assert replies[3].error is not None and replies[3].error.kind is ErrorKind.DEFECT
    assert "collect is only available in check" in replies[3].error.message
    # Both replies in failed concurrent round receive the defect
    assert replies[4].error is not None and replies[4].error.kind is ErrorKind.DEFECT
    assert replies[5].error is not None and replies[5].error.kind is ErrorKind.DEFECT
    assert "concurrent step can't mix" in replies[4].error.message
    # Interrupted incomplete round
    assert replies[6].id == 8
    assert replies[6].error is not None and replies[6].error.kind is ErrorKind.PROTOCOL
    assert "got only 1 before check" in replies[6].error.message


def test_reply_wraps_unnamed_failure_and_boot_check_failure_closes_trial() -> None:
    closed = []

    class _SimpleHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return "bad"

        def close(self, app: int, ctx: HostCtx) -> None:
            closed.append(app)

    class _ReplyFailTest(Test[None, dict[str, str]]):
        def info(self) -> TestInfo:
            return TestInfo(id="reply-fail", hosts=[], bug="boot_fail")

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"svc": _SimpleHost()}

        def choices(self, w: World[None]) -> list[Choice[dict[str, str]]]:
            return [Choice.exact({"kind": "ping"})]

        def act(self, w: World[None], action: dict[str, str]) -> None:
            w.send("svc", action)

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            from tear_host import FailureWire

            raise TestFailure(FailureWire(name=None, message="unexpected reply"))

        def check(self, w: World[None]) -> None:
            if w.bug == "boot_fail":
                assert_that(False, "boot-invariant", "broken on boot")

    # Boot check failure fails open AND closes the opened host.
    r_boot = _run_requests(_ReplyFailTest(), [(1, _open_req(bug="boot_fail"))])
    assert r_boot[0].ok is False
    assert r_boot[0].failure is not None
    assert r_boot[0].failure.name == "boot-invariant"
    assert len(closed) == 1

    # Reply unnamed TestFailure defaults name to action_tag ("ping").
    r_rep = _run_requests(
        _ReplyFailTest(),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action={"kind": "ping"})),
            (3, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (4, CloseRequest()),
        ],
    )
    assert r_rep[2].ok is False
    assert r_rep[2].failure is not None
    assert r_rep[2].failure.name == "ping"
    assert "reply to svc/ping (sent in step 1): unexpected reply" == r_rep[2].failure.message


def test_chunked_large_reply_and_malformed_request_error_reply() -> None:
    class _BigHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return "A" * 4000

    class _BigTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="big", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _BigHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[None], action: str) -> None:
            w.send("h", action)

    small_limits = Limits(max_frame_bytes=512, max_depth=64)
    inp = io.BytesIO(
        b"".join(
            [
                encode_request(1, _open_req()),
                encode_request(2, ActRequest(node="main", now_ns=1_000, action="go")),
                encode_request(3, CloseRequest()),
            ]
        )
    )
    out = io.BytesIO()
    serve_tests_streams(_BigTest(), inp, out, chunked=True, limits=small_limits)
    raw_lines = [line for line in out.getvalue().splitlines(keepends=True) if line.strip()]
    # Reply 2 must have been chunked into multiple frames!
    assert len(raw_lines) > 5
    reassembler = FrameReassembler(limits=small_limits)
    replies = []
    for line in raw_lines:
        assert len(line) <= small_limits.max_frame_bytes
        frame = reassembler.push_line(line)
        if frame is not None:
            replies.append(decode_reassembled_reply(frame, small_limits))
    assert replies[1].ok is True
    assert replies[1].result == "A" * 4000

    # Malformed request with usable id writes PROTOCOL error reply before raising.
    bad_in = io.BytesIO(b'{"v":4,"id":99,"op":"nonexistent"}\n')
    bad_out = io.BytesIO()
    with pytest.raises(ProtocolError):
        serve_tests_streams(_BigTest(), bad_in, bad_out)
    err_reply = decode_reply(bad_out.getvalue().strip())
    assert err_reply.id == 99
    assert err_reply.ok is False
    assert err_reply.error is not None
    assert err_reply.error.kind is ErrorKind.PROTOCOL


def test_dial_over_loopback_tcp_and_unix_socket() -> None:
    t = _CounterTest()

    # 1. Loopback TCP dial
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    received_hello: list[Any] = []
    received_desc: list[Reply] = []

    def _accept_and_drive(sock: socket.socket) -> None:
        conn, _ = sock.accept()
        with conn:
            r = conn.makefile("rb")
            w = conn.makefile("wb")
            hello_line = r.readline()
            received_hello.append(decode_hello(hello_line))
            w.write(encode_request(1, DescribeRequest()))
            w.flush()
            reply_line = r.readline()
            received_desc.append(decode_reply(reply_line))
            w.close()
            r.close()

    server_thread = threading.Thread(target=_accept_and_drive, args=(srv,), daemon=True)
    server_thread.start()
    try:
        dial(t, f"127.0.0.1:{port}", name="py-tcp", token="secret-tok")
        server_thread.join(timeout=5)
    finally:
        srv.close()

    assert len(received_hello) == 1
    assert received_hello[0].name == "py-tcp"
    assert received_hello[0].token == "secret-tok"
    assert len(received_desc) == 1
    assert decode_describe_result(received_desc[0].result).tests[0].id == "counter"

    # 2. Unix domain socket dial
    if hasattr(socket, "AF_UNIX"):
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "tear.sock")
            usock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            usock.bind(sock_path)
            usock.listen(1)
            received_hello.clear()
            received_desc.clear()
            uthread = threading.Thread(
                target=_accept_and_drive, args=(usock,), daemon=True
            )
            uthread.start()
            try:
                dial(t, sock_path, name="py-unix", token="unix-tok")
                uthread.join(timeout=5)
            finally:
                usock.close()
            assert received_hello[0].name == "py-unix"
            assert received_hello[0].token == "unix-tok"
            assert decode_describe_result(received_desc[0].result).tests[0].id == "counter"


def test_startup_validation_rejects_invalid_tests() -> None:
    class _BadHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    class _BadTest(Test[None, str]):
        def __init__(self, info: TestInfo, hosts_map: dict[str, Host[Any, Any, Any, Any]]) -> None:
            self._info = info
            self._hosts = hosts_map

        def info(self) -> TestInfo:
            return self._info

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return self._hosts

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return []

        def act(self, w: World[None], action: str) -> None:
            pass

    with pytest.raises(ValueError, match="at least one test"):
        _run_requests([], [])
    with pytest.raises(ValueError, match="empty id"):
        _run_requests(_BadTest(TestInfo(id="", hosts=[]), {"h": _BadHost()}), [])
    with pytest.raises(ValueError, match="given twice"):
        t = _BadTest(TestInfo(id="dup", hosts=[]), {"h": _BadHost()})
        _run_requests([t, t], [])
    with pytest.raises(ValueError, match="hosts must not be empty"):
        _run_requests(_BadTest(TestInfo(id="no-hosts", hosts=[]), {}), [])
    with pytest.raises(ValueError, match="concurrency"):
        _run_requests(
            _BadTest(TestInfo(id="bad-c", hosts=[], concurrency=1), {"h": _BadHost()}),
            [],
        )


def test_multi_test_multi_host_collect_limits_and_choice_validation() -> None:
    with pytest.raises(ValueError, match="weight"):
        Choice.exact("x", weight=0)
    with pytest.raises(ValueError, match="weight"):
        Choice.exact("x").with_weight(0)
    with pytest.raises(ValueError, match="empty"):
        Choice.generated("", g.bool())
    assert Choice.exact("x").with_weight(3).weight == 3

    class _NamedHost(Host[list[str], str, str, list[str]]):
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def open(self, ctx: HostCtx) -> list[str]:
            return []

        def act(self, app: list[str], action: str, ctx: HostCtx) -> str:
            app.append(action)
            return f"{self.tag}:{action}"

        def observe(self, app: list[str], ctx: HostCtx) -> list[str]:
            return list(app)

    class _MultiHostTest(Test[None, dict[str, str]]):
        def __init__(self, test_id: str) -> None:
            self._id = test_id
            self.received: list[tuple[str, JsonValue]] = []

        def info(self) -> TestInfo:
            return TestInfo(id=self._id, hosts=[], concurrency=3)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"a": _NamedHost("A"), "b": _NamedHost("B")}

        def choices(self, w: World[None]) -> list[Choice[dict[str, str]]]:
            return [Choice.exact({"host": "a", "v": "1"})]

        def act(self, w: World[None], action: dict[str, str]) -> None:
            if action.get("op") == "bad_app":
                w.app("missing")
                return
            w.send(action["host"], action["v"])

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            self.received.append((sent.id, reply))

        def check(self, w: World[None]) -> None:
            if w.bug == "empty_tag":
                w.collect("")
            elif w.bug == "long_tag":
                w.collect("x" * 1025)
            elif w.bug == "long_cat":
                w.collect("ok", category="c" * 257)
            elif w.bug == "too_many":
                for i in range(65):
                    w.collect(f"lbl-{i}")

    t1 = _MultiHostTest("first")
    t2 = _MultiHostTest("second")

    # Multi-test host requires explicit test name on open.
    r_ambig = _run_requests([t1, t2], [(1, _open_req())])
    assert r_ambig[0].error is not None
    assert r_ambig[0].error.kind is ErrorKind.PROTOCOL
    assert "first, second" in r_ambig[0].error.message

    # Open second test, run a concurrent round across both hosts, verify reply order & dict snapshot.
    sched3 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=3))
    replies = _run_requests(
        [t1, t2],
        [
            (1, _open_req(test="second")),
            (2, ActRequest(node="main", now_ns=100, action={"host": "b", "v": "b1"}, schedules=sched3)),
            (3, ActRequest(node="main", now_ns=100, action={"host": "a", "v": "a1"}, schedules=sched3)),
            (4, ActRequest(node="main", now_ns=100, action={"host": "b", "v": "b2"}, schedules=sched3)),
            (5, SettleRequest(node="main", now_ns=100)),
            (6, ReplyRequest(node="main", now_ns=100, calls=[])),
            (7, ActRequest(node="main", now_ns=100, action={"op": "bad_app"})),
            (8, CloseRequest()),
        ],
    )
    assert replies[0].ok is True
    assert [replies[1].result, replies[2].result, replies[3].result] == [
        "B:b1",
        "A:a1",
        "B:b2",
    ]
    assert replies[4].result == {"a": ["a1"], "b": ["b1", "b2"]}
    assert replies[5].ok is True
    assert t2.received == [("b#1", "B:b1"), ("a#1", "A:a1"), ("b#2", "B:b2")]
    assert replies[6].error is not None and replies[6].error.kind is ErrorKind.DEFECT
    assert "no host 'missing'" in replies[6].error.message

    # Collect validation defects.
    for bug_name in ("empty_tag", "long_tag", "long_cat", "too_many"):
        r_col = _run_requests(t1, [(1, _open_req(bug=bug_name))])
        assert r_col[0].ok is False
        assert r_col[0].error is not None
        assert r_col[0].error.kind is ErrorKind.DEFECT


def test_end_to_end_with_tear_cli(tmp_path: Path) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = tmp_path / "counter_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, g, serve_tests


            class CounterApp:
                def __init__(self, bug):
                    self.bug = bug
                    self.total = 0

                def add(self, n):
                    if self.bug == "overflow" and self.total + n > 6:
                        self.total = 0
                    else:
                        self.total += n
                    return self.total


            class CounterHost(Host):
                def open(self, ctx: HostCtx):
                    return CounterApp(ctx.bug)

                def act(self, app, action, ctx: HostCtx):
                    return app.add(action["n"])

                def observe(self, app, ctx: HostCtx):
                    return {"total": app.total}


            class CounterTest(Test):
                def info(self) -> TestInfo:
                    return TestInfo(id="counter", hosts=[], bug="overflow", max_steps=12)

                def hosts(self):
                    return {"app": CounterHost()}

                def state(self):
                    return 0

                def choices(self, w: World):
                    return [Choice.generated("add", g.object({"n": g.int(1, 4)}))]

                def act(self, w: World, action):
                    w.state += action["n"]
                    w.send("app", action)

                def check(self, w: World):
                    expect_eq("total-agrees", w.app("app").total, w.state)


            if __name__ == "__main__":
                serve_tests(CounterTest())
            """
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )
    host_cmd = f"{sys.executable} {script}"

    # 1. Fixed variant passes.
    fixed = subprocess.run(
        [str(tear_bin), "test", "--host", host_cmd, "--fixed", "--runs", "15", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fixed.returncode == 0, f"fixed failed: {fixed.stdout}\n{fixed.stderr}"

    # 2. Planted bug fails and shrinks.
    buggy = subprocess.run(
        [str(tear_bin), "test", "--host", host_cmd, "--plant-bug", "--runs", "30", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert buggy.returncode == 1, f"buggy did not fail: {buggy.stdout}\n{buggy.stderr}"
    report = json.loads(buggy.stdout)
    assert report["testId"] == "counter"
    assert report["failedRuns"] == 1
    assert report["failure"]["kind"]["kind"] == "assert"
    assert report["failure"]["kind"]["name"] == "total-agrees"
    token = report["failure"]["replayToken"]
    assert token.startswith("tpbt1_")

    # 3. Replay twice produces identical failure.
    replay = subprocess.run(
        [
            str(tear_bin),
            "test",
            "--host",
            host_cmd,
            "--test",
            "counter",
            "--plant-bug",
            "--replay",
            token,
            "--twice",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert replay.returncode == 1, f"replay failed unexpectedly: {replay.stdout}\n{replay.stderr}"
    replay_report = json.loads(replay.stdout)
    assert replay_report["failure"]["kind"]["name"] == "total-agrees"
