"""Protocol v4 serve loop, dial-in transport, and end-to-end `tear` CLI tests."""

from __future__ import annotations

from collections import Counter
import copy
import dataclasses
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
    assert replies[6].failure.name is not None
    assert replies[6].failure.name.startswith("plain_assert:test_serve.py:")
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


def test_open_returning_none_still_closes_on_close_and_open_rollback() -> None:
    events: list[str] = []

    class _NoneHost(Host[None, str, str, None]):
        def open(self, ctx: HostCtx) -> None:
            events.append("open:none")
            return None

        def act(self, app: None, action: str, ctx: HostCtx) -> str:
            return "ok"

        def close(self, app: None, ctx: HostCtx) -> None:
            events.append("close:none")

    class _FailingSecondHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            if ctx.bug == "fail-second":
                raise RuntimeError("second open failed")
            events.append("open:second")
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return "ok"

        def close(self, app: int, ctx: HostCtx) -> None:
            events.append("close:second")

    class _NoneAppTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="none-app", hosts=[], bug="fail-second")

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"first": _NoneHost(), "second": _FailingSecondHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[None], action: str) -> None:
            w.send("first", action)

    # Normal lifecycle: open returns None, close must still run.
    replies = _run_requests(_NoneAppTest(), [(1, _open_req()), (2, CloseRequest())])
    assert replies[0].ok is True and replies[1].ok is True
    assert events == ["open:none", "open:second", "close:second", "close:none"]

    # Rollback when second host fails open: first None-returning host must still close.
    events.clear()
    rollback_replies = _run_requests(_NoneAppTest(), [(1, _open_req(bug="fail-second"))])
    assert rollback_replies[0].ok is False
    assert events == ["open:none", "close:none"]


def test_async_test_hooks_rejected_at_startup_and_runtime() -> None:
    class _NoopHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    # 1. Startup rejection for `async def` on any Test hook.
    for hook in ("state", "choices", "act", "reply", "check"):

        class _BaseTest(Test[int, str]):
            def info(self) -> TestInfo:
                return TestInfo(id=f"async-{hook}", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"h": _NoopHost()}

            def choices(self, w: World[int]) -> list[Choice[str]]:
                return [Choice.exact("x")]

            def act(self, w: World[int], action: str) -> None:
                w.send("h", action)

        async def _async_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            return None

        bad_cls = type(f"_Async_{hook}", (_BaseTest,), {hook: _async_hook})
        with pytest.raises(ValueError, match=f"Test\\.{hook}"):
            _run_requests(bad_cls(), [(1, DescribeRequest())])

    # 2. Runtime rejection when a plain sync Test hook returns a coroutine (no RuntimeWarning).
    async def _coro() -> None:
        return None

    class _ReturningCoroTest(Test[Any, str]):
        def __init__(self, hook: str) -> None:
            self._hook = hook

        def info(self) -> TestInfo:
            return TestInfo(id=f"ret-coro-{self._hook}", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _NoopHost()}

        def state(self) -> Any:
            if self._hook == "state":
                return _coro()
            return 0

        def choices(self, w: World[Any]) -> Any:
            if self._hook == "choices":
                return _coro()
            return [Choice.exact("x")]

        def act(self, w: World[Any], action: str) -> Any:
            if self._hook == "act":
                return _coro()
            w.send("h", action)
            return None

        def reply(self, w: World[Any], sent: Sent, reply: JsonValue) -> Any:
            if self._hook == "reply":
                return _coro()
            return None

        def check(self, w: World[Any]) -> Any:
            if self._hook == "check":
                return _coro()
            return None

    # state -> fails open with defect
    r_state = _run_requests(_ReturningCoroTest("state"), [(1, _open_req())])
    assert r_state[0].ok is False and r_state[0].error is not None
    assert r_state[0].error.kind is ErrorKind.DEFECT

    # check -> fails boot check on open with defect
    r_check = _run_requests(_ReturningCoroTest("check"), [(1, _open_req())])
    assert r_check[0].ok is False and r_check[0].error is not None
    assert r_check[0].error.kind is ErrorKind.DEFECT

    # choices -> fails choices with defect
    r_choices = _run_requests(
        _ReturningCoroTest("choices"),
        [(1, _open_req()), (2, ChoicesRequest(now_ns=1_000, calls=[])), (3, CloseRequest())],
    )
    assert r_choices[1].ok is False and r_choices[1].error is not None
    assert r_choices[1].error.kind is ErrorKind.DEFECT

    # act -> fails act with defect
    r_act = _run_requests(
        _ReturningCoroTest("act"),
        [(1, _open_req()), (2, ActRequest(node="main", now_ns=1_000, action="x")), (3, CloseRequest())],
    )
    assert r_act[1].ok is False and r_act[1].error is not None
    assert r_act[1].error.kind is ErrorKind.DEFECT

    # reply -> fails reply with defect
    r_reply = _run_requests(
        _ReturningCoroTest("reply"),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="x")),
            (3, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (4, CloseRequest()),
        ],
    )
    assert r_reply[2].ok is False and r_reply[2].error is not None
    assert r_reply[2].error.kind is ErrorKind.DEFECT


def test_plain_assertion_error_identity_distinguishes_actions_and_locations() -> None:
    class _EchoHost(Host[dict[str, Any], Any, Any, None]):
        def open(self, ctx: HostCtx) -> dict[str, Any]:
            return {"last": None}

        def act(self, app: dict[str, Any], action: Any, ctx: HostCtx) -> Any:
            app["last"] = action
            return action

    class _IdentityTest(Test[None, Any]):
        def info(self) -> TestInfo:
            return TestInfo(id="identity", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"app": _EchoHost()}

        def choices(self, w: World[None]) -> list[Choice[Any]]:
            return [Choice.exact("a")]

        def act(self, w: World[None], action: Any) -> None:
            if action == {"op": "act_a"}:
                assert False, "act a"
            if action == {"op": "act_b"}:
                assert False, "act b"
            w.send("app", action)

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            if isinstance(reply, dict):
                assert reply.get("op") != "debit", "underflow"
                assert reply.get("op") != "credit", "overflow"
            elif isinstance(reply, int):
                assert reply != 1, "free order"
                assert reply != 2, "negative stock"

        def check(self, w: World[None]) -> None:
            last = w.app("app")["last"]
            assert last != "chk_a", "rule one"
            assert last != "chk_b", "rule two"

    replies = _run_requests(
        _IdentityTest(),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action={"op": "act_a"})),
            (3, ActRequest(node="main", now_ns=1_000, action={"op": "act_b"})),
            (4, ActRequest(node="main", now_ns=1_000, action={"op": "debit"})),
            (5, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (6, ActRequest(node="main", now_ns=1_000, action={"op": "credit"})),
            (7, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (8, ActRequest(node="main", now_ns=1_000, action=1)),
            (9, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (10, ActRequest(node="main", now_ns=1_000, action=2)),
            (11, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (12, ActRequest(node="main", now_ns=1_000, action="chk_a")),
            (13, CheckRequest(now_ns=1_000, calls=[])),
            (14, ActRequest(node="main", now_ns=1_000, action="chk_b")),
            (15, CheckRequest(now_ns=1_000, calls=[])),
            (16, CloseRequest()),
        ],
    )
    names = [
        replies[1].failure.name,  # type: ignore[union-attr]
        replies[2].failure.name,  # type: ignore[union-attr]
        replies[4].failure.name,  # type: ignore[union-attr]
        replies[6].failure.name,  # type: ignore[union-attr]
        replies[8].failure.name,  # type: ignore[union-attr]
        replies[10].failure.name,  # type: ignore[union-attr]
        replies[12].failure.name,  # type: ignore[union-attr]
        replies[14].failure.name,  # type: ignore[union-attr]
    ]
    # Every distinct assertion site has a distinct non-"assert" name without absolute paths.
    assert len(set(names)) == len(names), f"colliding assertion names: {names}"
    for name in names:
        assert name is not None
        assert name != "assert"
        assert "/" not in name and "\\" not in name
        assert "test_serve.py:" in name
    assert names[0].startswith("act_a:test_serve.py:")
    assert names[1].startswith("act_b:test_serve.py:")
    assert names[2].startswith("debit:test_serve.py:")
    assert names[3].startswith("credit:test_serve.py:")
    assert names[4].startswith("app:test_serve.py:")
    assert names[5].startswith("app:test_serve.py:")
    assert names[6].startswith("check:test_serve.py:")
    assert names[7].startswith("check:test_serve.py:")


def test_plain_assertion_shrink_preserves_distinct_symptom_e2e(tmp_path: Path) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = tmp_path / "identity_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            from tear_host import Choice, Host, Test, TestInfo, g, serve_tests


            class Billing(Host):
                def open(self, ctx):
                    return {}

                def act(self, app, qty, ctx):
                    return {
                        "price": 0 if ctx.bug and qty == 1 else 2 * qty,
                        "stock": -1 if ctx.bug and qty > 1 else 10 - qty,
                    }


            class Checkout(Test):
                def info(self):
                    return TestInfo(id="checkout", hosts=[], bug="both", max_steps=1)

                def hosts(self):
                    return {"billing": Billing()}

                def choices(self, w):
                    return [Choice.generated("buy", g.int(1, 9))]

                def act(self, w, action):
                    w.send("billing", action)

                def reply(self, w, sent, reply):
                    assert reply["price"] > 0, "free order"
                    assert reply["stock"] >= 0, "negative stock"


            serve_tests(Checkout())
            """
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )
    host_cmd = f"{sys.executable} {script}"
    res = subprocess.run(
        [
            str(tear_bin),
            "test",
            "--host",
            host_cmd,
            "--seed",
            "42",
            "--plant-bug",
            "--runs",
            "12",
            "--keep-going",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1, f"unexpected output: {res.stdout}\n{res.stderr}"
    report = json.loads(res.stdout)
    operators = {f["origin"]["operator"] for f in report["failures"]}
    assert len(operators) == 2, f"expected 2 distinct failure identities, got {operators}"


def test_buffered_stdout_flushed_per_trial_and_twice_identical_e2e(tmp_path: Path) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = tmp_path / "stdout_flush_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import sys
            from tear_host import Choice, Host, Test, TestInfo, serve_tests


            class LoudHost(Host):
                def open(self, ctx):
                    return {}

                def act(self, app, action, ctx):
                    print("stdout marker: " + ("x" * 5000))
                    print("stderr marker", file=sys.stderr)
                    raise ValueError("order failed")


            class LoudTest(Test):
                def info(self):
                    return TestInfo(id="loud", hosts=[], max_steps=1)

                def hosts(self):
                    return {"svc": LoudHost()}

                def choices(self, w):
                    return [Choice.exact("go")]

                def act(self, w, action):
                    w.send("svc", action)


            serve_tests(LoudTest())
            """
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )
    host_cmd = f"{sys.executable} {script}"
    first = subprocess.run(
        [str(tear_bin), "test", "--host", host_cmd, "--seed", "42", "--runs", "1", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 1
    first_report = json.loads(first.stdout)
    msg = first_report["failure"]["kind"]["message"]
    assert "stdout marker:" in msg, f"stdout missing from trial failure: {msg}"
    assert "stderr marker" in msg
    token = first_report["failure"]["replayToken"]

    twice = subprocess.run(
        [
            str(tear_bin),
            "test",
            "--host",
            host_cmd,
            "--test",
            "loud",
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
    assert twice.returncode == 1, f"twice failed: {twice.stdout}\n{twice.stderr}"
    twice_report = json.loads(twice.stdout)
    assert twice_report["identical"] is True, f"diverged across replays: {twice_report}"


def test_check_and_choices_cannot_mutate_trial_state() -> None:
    class _StubHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    class _MutateInCheckTest(Test[list[int], str]):
        def info(self) -> TestInfo:
            return TestInfo(id="mut-check", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _StubHost()}

        def state(self) -> list[int]:
            return [2, 1]

        def choices(self, w: World[list[int]]) -> list[Choice[str]]:
            return [Choice.exact("x")]

        def act(self, w: World[list[int]], action: str) -> None:
            w.send("h", action)

        def check(self, w: World[list[int]]) -> None:
            w.state = sorted(w.state)

    class _MutateInChoicesTest(_MutateInCheckTest):
        def info(self) -> TestInfo:
            return TestInfo(id="mut-choices", hosts=[])

        def check(self, w: World[list[int]]) -> None:
            return None

        def choices(self, w: World[list[int]]) -> list[Choice[str]]:
            w.state = [99]
            return [Choice.exact("x")]

    r_check = _run_requests(_MutateInCheckTest(), [(1, _open_req())])
    assert r_check[0].ok is False and r_check[0].error is not None
    assert r_check[0].error.kind is ErrorKind.DEFECT
    assert "check is read-only" in r_check[0].error.message

    r_choices = _run_requests(
        _MutateInChoicesTest(),
        [(1, _open_req()), (2, ChoicesRequest(now_ns=1_000, calls=[])), (3, CloseRequest())],
    )
    assert r_choices[0].ok is True
    assert r_choices[1].ok is False and r_choices[1].error is not None
    assert r_choices[1].error.kind is ErrorKind.DEFECT
    assert "choices is read-only" in r_choices[1].error.message
    assert r_choices[1].state == [2, 1]


def test_next_timer_ns_exception_returns_defect_and_preserves_prior_failure() -> None:
    class _TimerHost(Host[dict[str, bool], str, str, None]):
        def open(self, ctx: HostCtx) -> dict[str, bool]:
            return {"boom": ctx.bug == "open-timer"}

        def act(self, app: dict[str, bool], action: str, ctx: HostCtx) -> str:
            if action in ("timer-ok", "timer-assert"):
                app["boom"] = True
            return action

        def next_timer_ns(self, app: dict[str, bool]) -> int | None:
            if app["boom"]:
                app["boom"] = False
                raise RuntimeError("timer read failed")
            return None

    class _TimerTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="timer-err", hosts=[], bug="open-timer")

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _TimerHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("timer-ok")]

        def act(self, w: World[None], action: str) -> None:
            if action == "timer-assert":
                w.app("h")["boom"] = True
                expect_eq("bad-reply", 2, 1)
            w.send("h", action)

    replies = _run_requests(
        _TimerTest(),
        [
            # Failing next_timer_ns on open -> defect reply, host stays alive
            (1, _open_req(bug="open-timer")),
            # Clean open succeeds
            (2, _open_req()),
            # Failing next_timer_ns after ok act -> defect reply
            (3, ActRequest(node="main", now_ns=1_000, action="timer-ok")),
            # Failing next_timer_ns after assertion failure -> preserves assertion failure!
            (4, ActRequest(node="main", now_ns=2_000, action="timer-assert")),
            (5, CloseRequest()),
        ],
    )
    assert replies[0].ok is False and replies[0].error is not None
    assert replies[0].error.kind is ErrorKind.DEFECT
    assert "timer read failed" in replies[0].error.message
    assert replies[1].ok is True
    assert replies[2].ok is False and replies[2].error is not None
    assert replies[2].error.kind is ErrorKind.DEFECT
    assert "timer read failed" in replies[2].error.message
    assert replies[3].ok is False and replies[3].error is not None
    assert replies[3].error.kind is ErrorKind.ASSERT
    assert replies[3].failure is not None
    assert replies[3].failure.name == "bad-reply"
    assert replies[4].ok is True


def test_close_failure_and_assertion_reported_while_closing_remaining_hosts() -> None:
    closed: list[str] = []

    class _FirstHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 1

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return "ok"

        def close(self, app: int, ctx: HostCtx) -> None:
            closed.append("first")

    class _FailingCloseHost(Host[str | None, str, str, None]):
        def open(self, ctx: HostCtx) -> str | None:
            return ctx.bug

        def act(self, app: str | None, action: str, ctx: HostCtx) -> str:
            return "ok"

        def close(self, app: str | None, ctx: HostCtx) -> None:
            closed.append("second")
            if app == "assert-close":
                expect_eq("queue-empty", 1, 0)
            if app == "error-close":
                raise RuntimeError("commit failed")

    class _CloseFailTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="close-fail", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"first": _FirstHost(), "second": _FailingCloseHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[None], action: str) -> None:
            w.send("first", action)

    replies = _run_requests(
        _CloseFailTest(),
        [
            (1, _open_req(bug="assert-close")),
            (2, CloseRequest()),
            (3, _open_req(bug="error-close")),
            (4, CloseRequest()),
            (5, _open_req(bug=None)),
            (6, CloseRequest()),
        ],
    )
    assert replies[0].ok is True
    assert replies[1].ok is False and replies[1].error is not None
    assert replies[1].error.kind is ErrorKind.ASSERT
    assert replies[1].failure is not None and replies[1].failure.name == "queue-empty"

    assert replies[2].ok is True
    assert replies[3].ok is False and replies[3].error is not None
    assert replies[3].error.kind is ErrorKind.DEFECT
    assert "commit failed" in replies[3].error.message

    assert replies[4].ok is True and replies[5].ok is True
    # Both hosts closed on every trial despite the second host failing close!
    assert closed == ["second", "first", "second", "first", "second", "first"]


def test_app_mutating_action_does_not_mutate_sent_action() -> None:
    class _MutatingHost(Host[int, dict[str, Any], int, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: dict[str, Any], ctx: HostCtx) -> int:
            action["qty"] = 999
            action["nested"]["k"] = "mutated"
            return 999

    class _MutatingTest(Test[None, dict[str, Any]]):
        def __init__(self) -> None:
            self.observed_sent: list[JsonValue] = []

        def info(self) -> TestInfo:
            return TestInfo(id="mutate-action", hosts=[], concurrency=2)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"app": _MutatingHost()}

        def choices(self, w: World[None]) -> list[Choice[dict[str, Any]]]:
            return [Choice.exact({"qty": 1, "nested": {"k": "orig"}})]

        def act(self, w: World[None], action: dict[str, Any]) -> None:
            w.send("app", action)

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            self.observed_sent.append(sent.action)
            assert isinstance(sent.action, dict)
            expect_eq("echo", reply, sent.action["qty"])

    t = _MutatingTest()
    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    replies = _run_requests(
        t,
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action={"qty": 1, "nested": {"k": "orig"}})),
            (3, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (
                4,
                ActRequest(
                    node="main",
                    now_ns=2_000,
                    action={"qty": 2, "nested": {"k": "orig2"}},
                    schedules=sched2,
                ),
            ),
            (
                5,
                ActRequest(
                    node="main",
                    now_ns=2_000,
                    action={"qty": 3, "nested": {"k": "orig3"}},
                    schedules=sched2,
                ),
            ),
            (6, ReplyRequest(node="main", now_ns=2_000, calls=[])),
            (7, CloseRequest()),
        ],
    )
    assert replies[2].ok is False and replies[2].failure is not None
    assert replies[2].failure.expected == 1
    assert replies[2].failure.observed == 999
    assert replies[5].ok is False and replies[5].failure is not None
    assert replies[5].failure.expected == 2
    assert replies[5].failure.observed == 999
    assert t.observed_sent == [
        {"qty": 1, "nested": {"k": "orig"}},
        {"qty": 2, "nested": {"k": "orig2"}},
    ]


def test_test_failure_and_known_bug_in_settle_preserve_assert_kind() -> None:
    class _SettleAssertHost(Host[str | None, str, str, None]):
        def open(self, ctx: HostCtx) -> str | None:
            return ctx.bug

        def act(self, app: str | None, action: str, ctx: HostCtx) -> str:
            return action

        def settle(self, app: str | None, ctx: HostCtx) -> None:
            if app == "assert":
                expect_eq("settle-inv", 1, 2)
            if app == "known":
                known_bug("stale", issue="BUG-42")

    class _SettleAssertTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="settle-assert", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _SettleAssertHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("x")]

        def act(self, w: World[None], action: str) -> None:
            w.send("h", action)

    r_assert = _run_requests(_SettleAssertTest(), [(1, _open_req(bug="assert"))])
    assert r_assert[0].ok is False and r_assert[0].error is not None
    assert r_assert[0].error.kind is ErrorKind.ASSERT
    assert r_assert[0].failure is not None and r_assert[0].failure.name == "settle-inv"

    r_known = _run_requests(_SettleAssertTest(), [(1, _open_req(bug="known"))])
    assert r_known[0].ok is False and r_known[0].error is not None
    assert r_known[0].error.kind is ErrorKind.ASSERT
    assert r_known[0].failure is not None
    assert r_known[0].failure.name == "stale"
    assert r_known[0].failure.known_bug is True
    assert r_known[0].failure.issue == "BUG-42"


def test_deliver_turn_rejected_as_protocol_error_on_single_node_host() -> None:
    replies = _run_requests(
        _CounterTest(),
        [
            (1, _open_req()),
            (2, TurnRequest(node="main", now_ns=2_000, deliver={"kind": "end"})),
            (3, TurnRequest(node="main", now_ns=3_000, timers=True)),
            (4, CloseRequest()),
        ],
    )
    assert replies[0].ok is True
    assert replies[1].ok is False and replies[1].error is not None
    assert replies[1].error.kind is ErrorKind.PROTOCOL
    assert "deliver" in replies[1].error.message
    assert replies[2].ok is True
    assert replies[3].ok is True


def test_plain_assertion_identity_distinguishes_same_line_and_helper_calls() -> None:
    def _inner(cond: bool, msg: str) -> None:
        assert cond, msg

    def _ensure(cond: bool, msg: str) -> None:
        _inner(cond, msg)

    class _BillingHost(Host[dict[str, Any], Any, Any, None]):
        def open(self, ctx: HostCtx) -> dict[str, Any]:
            return {"last": None}

        def act(self, app: dict[str, Any], action: Any, ctx: HostCtx) -> Any:
            app["last"] = action
            return action

    class _LocationTest(Test[None, Any]):
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def info(self) -> TestInfo:
            return TestInfo(id=f"loc-{self._mode}", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"billing": _BillingHost()}

        def choices(self, w: World[None]) -> list[Choice[Any]]:
            return [Choice.exact(1)]

        def act(self, w: World[None], action: Any) -> None:
            w.send("billing", action)

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            assert isinstance(reply, dict)
            price, stock = reply["price"], reply["stock"]
            if self._mode == "same":
                assert price > 0, "free order"; assert stock >= 0, "negative stock"
            elif self._mode == "helper":
                _ensure(price > 0, "free order")
                _ensure(stock >= 0, "negative stock")
            elif self._mode == "helper-same-line":
                _ensure(price > 0, "free order"); _ensure(stock >= 0, "negative stock")

        def check(self, w: World[None]) -> None:
            last = w.app("billing")["last"]
            if self._mode == "check-helper" and isinstance(last, dict):
                _ensure(last["price"] > 0, "free order")
                _ensure(last["stock"] >= 0, "negative stock")

    free_order = {"price": 0, "stock": 9}
    neg_stock = {"price": 4, "stock": -1}

    for mode in ("same", "helper", "helper-same-line"):
        replies = _run_requests(
            _LocationTest(mode),
            [
                (1, _open_req()),
                (2, ActRequest(node="main", now_ns=1_000, action=free_order)),
                (3, ReplyRequest(node="main", now_ns=1_000, calls=[])),
                (4, ActRequest(node="main", now_ns=2_000, action=neg_stock)),
                (5, ReplyRequest(node="main", now_ns=2_000, calls=[])),
                (6, CloseRequest()),
            ],
        )
        f1 = replies[2].failure
        f2 = replies[4].failure
        assert f1 is not None and f2 is not None
        assert f1.name is not None and f2.name is not None
        assert f1.name != f2.name, f"mode={mode} collided: {f1.name!r} == {f2.name!r}"
        assert "/" not in f1.name and "\\" not in f1.name
        assert "/" not in f2.name and "\\" not in f2.name
        assert ":serve.py:" not in f1.name and ">serve.py:" not in f1.name
        assert ":serve.py:" not in f2.name and ">serve.py:" not in f2.name
        if "helper" in mode:
            assert ">" in f1.name and ">" in f2.name

    chk_replies = _run_requests(
        _LocationTest("check-helper"),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action=free_order)),
            (3, CheckRequest(now_ns=1_000, calls=[])),
            (4, ActRequest(node="main", now_ns=2_000, action=neg_stock)),
            (5, CheckRequest(now_ns=2_000, calls=[])),
            (6, CloseRequest()),
        ],
    )
    cf1 = chk_replies[2].failure
    cf2 = chk_replies[4].failure
    assert cf1 is not None and cf2 is not None
    assert cf1.name is not None and cf2.name is not None
    assert cf1.name != cf2.name, f"check-helper collided: {cf1.name!r} == {cf2.name!r}"
    assert ">" in cf1.name and ":serve.py:" not in cf1.name and ">serve.py:" not in cf1.name


def test_plain_assertion_shrink_preserves_distinct_symptom_same_line_and_helper_e2e(
    tmp_path: Path,
) -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = tmp_path / "locations_host.py"
    script.write_text(
        textwrap.dedent(
            """\
            import sys
            from tear_host import Choice, Host, Test, TestInfo, expect_eq, g, serve_tests

            mode = sys.argv[1]


            def ensure(condition, message):
                assert condition, message


            class Billing(Host):
                def open(self, ctx):
                    return None

                def act(self, app, qty, ctx):
                    return {
                        "price": 0 if qty == 1 else 2 * qty,
                        "stock": -1 if qty > 1 else 10 - qty,
                    }


            class Checkout(Test):
                def info(self):
                    return TestInfo(id="location", hosts=["billing"], max_steps=1)

                def hosts(self):
                    return {"billing": Billing()}

                def choices(self, w):
                    return [Choice.generated("buy", g.int(1, 9))]

                def act(self, w, action):
                    w.send("billing", action)

                def reply(self, w, sent, reply):
                    price, stock = reply["price"], reply["stock"]
                    if mode == "same":
                        assert price > 0, "free order"; assert stock >= 0, "negative stock"
                    elif mode == "helper":
                        ensure(price > 0, "free order")
                        ensure(stock >= 0, "negative stock")
                    elif mode == "multi":
                        assert (
                            price > 0
                        ), "free order"
                        assert (
                            stock >= 0
                        ), "negative stock"
                    elif mode == "named":
                        expect_eq("priced", price > 0, True)
                        expect_eq("available", stock >= 0, True)


            serve_tests(Checkout())
            """
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(src_dir)
    )

    for mode in ("same", "helper", "multi", "named"):
        host_cmd = f"{sys.executable} {script} {mode}"
        # 1. Single failing run (seed 42 starts with qty > 1 -> negative stock):
        #    shrinking must preserve the original negative-stock symptom, not replace with free order.
        unshrunk = subprocess.run(
            [str(tear_bin), "test", "--host", host_cmd, "--seed", "42", "--runs", "1", "--no-shrink", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        shrunk = subprocess.run(
            [str(tear_bin), "test", "--host", host_cmd, "--seed", "42", "--runs", "1", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert unshrunk.returncode == 1 and shrunk.returncode == 1
        unshrunk_rep = json.loads(unshrunk.stdout)
        shrunk_rep = json.loads(shrunk.stdout)
        assert (
            shrunk_rep["failure"]["kind"]["name"] == unshrunk_rep["failure"]["kind"]["name"]
        ), f"mode={mode} changed symptom during shrink: {unshrunk_rep['failure']['kind']} -> {shrunk_rep['failure']['kind']}"
        if mode != "named":
            assert "negative stock" in shrunk_rep["failure"]["kind"]["message"], (
                f"mode={mode} lost negative stock after shrink: {shrunk_rep['failure']['kind']}"
            )

        # 2. 12 trials with --keep-going must find 2 distinct failure operators.
        batch = subprocess.run(
            [str(tear_bin), "test", "--host", host_cmd, "--seed", "42", "--runs", "12", "--keep-going", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert batch.returncode == 1
        batch_rep = json.loads(batch.stdout)
        operators = {f["origin"]["operator"] for f in batch_rep["failures"]}
        assert len(operators) == 2, f"mode={mode}: expected 2 operators, got {operators}"


def test_check_and_choices_block_in_place_state_mutations() -> None:
    @dataclasses.dataclass
    class _Model:
        items: list[int]
        count: int = 0

    class _StubHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    def _make_test(
        initial_state: Any,
        mutate_fn: Any,
        *,
        in_choices: bool,
    ) -> Test[Any, str]:
        class _MutTest(Test[Any, str]):
            def info(self) -> TestInfo:
                return TestInfo(id="ro-mut", hosts=[])

            def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
                return {"h": _StubHost()}

            def state(self) -> Any:
                return copy.deepcopy(initial_state)

            def choices(self, w: World[Any]) -> list[Choice[str]]:
                if in_choices:
                    mutate_fn(w)
                return [Choice.exact("x")]

            def act(self, w: World[Any], action: str) -> None:
                w.send("h", action)

            def check(self, w: World[Any]) -> None:
                if not in_choices:
                    mutate_fn(w)

        return _MutTest()

    cases: list[tuple[str, Any, Any]] = [
        ("list-sort", [2, 1], lambda w: w.state.sort()),
        ("list-append", [2, 1], lambda w: w.state.append(3)),
        ("list-setitem", [2, 1], lambda w: w.state.__setitem__(0, 9)),
        ("list-iadd", [2, 1], lambda w: w.state.__iadd__([3])),
        ("dict-setitem", {"a": [2, 1]}, lambda w: w.state.__setitem__("b", 2)),
        ("dict-delitem", {"a": [2, 1]}, lambda w: w.state.__delitem__("a")),
        ("dict-update", {"a": [2, 1]}, lambda w: w.state.update({"b": 2})),
        ("nested-list-append", {"a": [2, 1]}, lambda w: w.state["a"].append(9)),
        ("nested-list-sort", {"a": [2, 1]}, lambda w: w.state["a"].sort()),
        ("tuple-nested-list", ([2, 1],), lambda w: w.state[0].append(9)),
        ("set-add", {1, 2}, lambda w: w.state.add(3)),
        ("set-discard", {1, 2}, lambda w: w.state.discard(1)),
        ("dataclass-attr", _Model([2, 1], 0), lambda w: setattr(w.state, "count", 5)),
        ("dataclass-list", _Model([2, 1], 0), lambda w: w.state.items.sort()),
        ("counter-update", Counter(start=0), lambda w: w.state.update(["start"])),
        ("counter-iadd", Counter(start=0), lambda w: w.state.__setitem__("start", w.state["start"] + 1)),
    ]

    for label, init, mutator in cases:
        # 1. Mutation in check (boot check on open) -> DEFECT "check is read-only"
        r_chk = _run_requests(_make_test(init, mutator, in_choices=False), [(1, _open_req())])
        assert r_chk[0].ok is False and r_chk[0].error is not None, (
            f"check mutation {label} was allowed!"
        )
        assert r_chk[0].error.kind is ErrorKind.DEFECT, (
            f"check mutation {label} wrong kind: {r_chk[0].error}"
        )
        assert "check is read-only" in r_chk[0].error.message, (
            f"check mutation {label} wrong msg: {r_chk[0].error.message}"
        )

        # 2. Mutation in choices -> DEFECT "choices is read-only"
        #    (Skip JSON-unencodable states for OpenRequest state encoding: test via JSON-encodable check below)
        if not isinstance(init, (set, tuple, _Model)):
            r_ch = _run_requests(
                _make_test(init, mutator, in_choices=True),
                [(1, _open_req()), (2, ChoicesRequest(now_ns=1_000, calls=[])), (3, CloseRequest())],
            )
            assert r_ch[0].ok is True
            assert r_ch[1].ok is False and r_ch[1].error is not None, (
                f"choices mutation {label} was allowed!"
            )
            assert r_ch[1].error.kind is ErrorKind.DEFECT
            assert "choices is read-only" in r_ch[1].error.message
            assert r_ch[1].state == init

    # Also test set / tuple / dataclass in choices directly on _Trial (no JSON state serialization needed)
    from tear_host.serve import _Trial

    for label, init, mutator in [
        ("set-add", {1, 2}, lambda w: w.state.add(3)),
        ("tuple-nested-list", ([2, 1],), lambda w: w.state[0].append(9)),
        ("dataclass-attr", _Model([2, 1], 0), lambda w: setattr(w.state, "count", 5)),
        ("dataclass-list", _Model([2, 1], 0), lambda w: w.state.items.sort()),
        ("counter-update", Counter(start=0), lambda w: w.state.update(["start"])),
        ("counter-iadd", Counter(start=0), lambda w: w.state.__setitem__("start", w.state["start"] + 1)),
    ]:
        t = _make_test(init, mutator, in_choices=True)
        trial = _Trial(t, t.info(), _open_req())
        try:
            with pytest.raises(HostError, match="choices is read-only"):
                trial.choices(calls=[], now_ns=1_000, step=1, begin_step=True)
            assert trial._state == init, f"{label} corrupted underlying _state: {trial._state!r}"
        finally:
            trial.close()

    # Mutation in check followed by a failing assertion still reports check is read-only
    # without corrupting trial state.
    def _mutate_then_assert(w: World[Any]) -> None:
        w.state["items"].sort()
        expect_eq("fifo", [2, 1], w.state["items"])

    r_mut_assert = _run_requests(
        _make_test({"items": [2, 1]}, _mutate_then_assert, in_choices=False),
        [(1, _open_req())],
    )
    assert r_mut_assert[0].ok is False and r_mut_assert[0].error is not None
    assert r_mut_assert[0].error.kind is ErrorKind.DEFECT
    assert "check is read-only" in r_mut_assert[0].error.message

    # Non-mutating reads in check & choices preserve exact built-in types (list/dict)
    # and continue to work seamlessly.
    def _clean_reads(w: World[Any]) -> None:
        assert type(w.state) is dict
        assert type(w.state["items"]) is list
        assert w.state == {"items": [2, 1]}
        assert sorted(w.state["items"]) == [1, 2]
        local_copy = w.state["items"].copy()
        local_copy.sort()
        assert local_copy == [1, 2]
        deep = copy.deepcopy(w.state)
        deep["items"].append(99)
        assert w.state["items"] == [2, 1]
        expect_eq("fifo", [2, 1], w.state["items"])

    for in_choices in (False, True):
        r_clean = _run_requests(
            _make_test({"items": [2, 1]}, _clean_reads, in_choices=in_choices),
            [(1, _open_req()), (2, ChoicesRequest(now_ns=1_000, calls=[])), (3, CloseRequest())],
        )
        assert all(r.ok for r in r_clean), (
            f"clean reads (in_choices={in_choices}) failed: {[r.error for r in r_clean if not r.ok]}"
        )


def test_multi_host_round_and_multi_reply_unmasked_beats_masked() -> None:
    # 1. Multi-host concurrent round: host A raises known_bug("dup"), host B raises unmasked balance.
    class _HostA(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            known_bug("dup")

    class _HostB(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            expect_eq("balance", 0, 1)
            return "ok"

    class _MultiHostRoundTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="multi-host-round", hosts=[], concurrency=2, max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"a": _HostA(), "b": _HostB()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("a"), Choice.exact("b")]

        def act(self, w: World[None], action: str) -> None:
            w.send(action, action)

    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    mh_replies = _run_requests(
        _MultiHostRoundTest(),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="a", schedules=sched2)),
            (3, ActRequest(node="main", now_ns=1_000, action="b", schedules=sched2)),
            (4, CloseRequest()),
        ],
    )
    assert mh_replies[0].ok is True
    for r in (mh_replies[1], mh_replies[2]):
        assert r.ok is False and r.failure is not None
        assert r.failure.name == "balance"
        assert r.failure.known_bug is False
    assert mh_replies[3].ok is True

    # 2. Multi-reply Test.reply: reply 0 raises known_bug("dup"), reply 1 raises unmasked balance.
    class _OkHost(Host[int, str, str, None]):
        def open(self, ctx: HostCtx) -> int:
            return 0

        def act(self, app: int, action: str, ctx: HostCtx) -> str:
            return action

    class _MultiReplyTest(Test[None, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="multi-reply", hosts=[], concurrency=2, max_steps=1)

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _OkHost()}

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("first"), Choice.exact("second")]

        def act(self, w: World[None], action: str) -> None:
            w.send("h", action)

        def reply(self, w: World[None], sent: Sent, reply: JsonValue) -> None:
            if reply == "first":
                known_bug("dup")
            expect_eq("balance", 0, 1)

    mr_replies = _run_requests(
        _MultiReplyTest(),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="first", schedules=sched2)),
            (3, ActRequest(node="main", now_ns=1_000, action="second", schedules=sched2)),
            (4, ReplyRequest(node="main", now_ns=1_000, calls=[])),
            (5, CloseRequest()),
        ],
    )
    assert mr_replies[0].ok is True
    assert mr_replies[1].ok is True
    assert mr_replies[2].ok is True
    assert mr_replies[3].ok is False and mr_replies[3].failure is not None
    assert mr_replies[3].failure.name == "balance"
    assert mr_replies[3].failure.known_bug is False
    assert mr_replies[4].ok is True

    # 3. _finish_reply: unmasked state-encoding error overrides masked known_bug from act.
    class _BadStateAfterMaskedActTest(Test[Any, str]):
        def info(self) -> TestInfo:
            return TestInfo(id="masked-then-bad-state", hosts=[])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"h": _OkHost()}

        def state(self) -> Any:
            return {"ok": True}

        def choices(self, w: World[Any]) -> list[Choice[str]]:
            return [Choice.exact("go")]

        def act(self, w: World[Any], action: str) -> None:
            w.state = {1, 2}  # non-JSON state -> encode_state raises unmasked TestFailure("state")
            known_bug("dup")

    bs_replies = _run_requests(
        _BadStateAfterMaskedActTest(),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="go")),
            (3, CloseRequest()),
        ],
    )
    assert bs_replies[0].ok is True
    assert bs_replies[1].ok is False and bs_replies[1].failure is not None
    assert bs_replies[1].failure.name == "state"
    assert bs_replies[1].failure.known_bug is False


def test_startup_rollback_close_error_and_recorded_send_beat_masked_bug() -> None:
    """Startup rollback close errors and recorded invalid sends beat masked known_bug failures."""
    from decimal import Decimal

    from tear_host import known_bug

    # 1. Startup rollback: masked known_bug in second host's open OR boot check(step=0)
    #    must not hide an unmasked error raised by the first host's close().
    class _FailingCloseHost(Host[dict[str, bool], str, str, None]):
        def __init__(self, *, fail_close: bool) -> None:
            self._fail_close = fail_close

        def open(self, ctx: HostCtx) -> dict[str, bool]:
            return {"closed": False}

        def act(self, app: dict[str, bool], action: str, ctx: HostCtx) -> str:
            return "ok"

        def close(self, app: dict[str, bool], ctx: HostCtx) -> None:
            app["closed"] = True
            if self._fail_close:
                raise RuntimeError("FOREIGN KEY constraint failed")

    class _SecondOpenHost(Host[None, str, str, None]):
        def __init__(self, *, raise_kind: str | None) -> None:
            self._raise_kind = raise_kind

        def open(self, ctx: HostCtx) -> None:
            if self._raise_kind == "masked":
                known_bug("unavailable")
            if self._raise_kind == "unmasked":
                expect_eq("startup-real", 0, 1)
            return None

        def act(self, app: None, action: str, ctx: HostCtx) -> str:
            return "ok"

    class _RollbackTest(Test[None, str]):
        def __init__(
            self,
            *,
            fail_close: bool,
            second_open: str | None = None,
            boot_masked: bool = False,
        ) -> None:
            self._fail_close = fail_close
            self._second_open = second_open
            self._boot_masked = boot_masked

        def info(self) -> TestInfo:
            return TestInfo(id="rollback-mask", hosts=["orders", "accounts"])

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {
                "orders": _FailingCloseHost(fail_close=self._fail_close),
                "accounts": _SecondOpenHost(raise_kind=self._second_open),
            }

        def choices(self, w: World[None]) -> list[Choice[str]]:
            return [Choice.exact("read")]

        def act(self, w: World[None], action: str) -> None:
            w.send("orders", action)

        def check(self, w: World[None]) -> None:
            if self._boot_masked and w.step == 0:
                known_bug("unavailable")

    # 1a. Masked known_bug in second host's open + unmasked close failure -> unmasked close failure wins.
    r_open = _run_requests(
        _RollbackTest(fail_close=True, second_open="masked"),
        [(1, _open_req())],
    )
    assert r_open[0].ok is False and r_open[0].error is not None
    assert r_open[0].error.kind is ErrorKind.DEFECT
    assert "FOREIGN KEY constraint failed" in r_open[0].error.message

    # 1b. Masked known_bug in boot check(step=0) + unmasked close failure -> unmasked close failure wins.
    r_boot = _run_requests(
        _RollbackTest(fail_close=True, boot_masked=True),
        [(1, _open_req())],
    )
    assert r_boot[0].ok is False and r_boot[0].error is not None
    assert r_boot[0].error.kind is ErrorKind.DEFECT
    assert "FOREIGN KEY constraint failed" in r_boot[0].error.message

    # 1c. Unmasked startup failure + unmasked close failure -> earlier unmasked startup failure wins.
    r_unmasked = _run_requests(
        _RollbackTest(fail_close=True, second_open="unmasked"),
        [(1, _open_req())],
    )
    assert r_unmasked[0].ok is False and r_unmasked[0].failure is not None
    assert r_unmasked[0].failure.name == "startup-real"
    assert r_unmasked[0].failure.known_bug is False

    # 1d. Masked boot known_bug + clean close -> masked known_bug is preserved.
    r_clean = _run_requests(
        _RollbackTest(fail_close=False, boot_masked=True),
        [(1, _open_req())],
    )
    assert r_clean[0].ok is False and r_clean[0].failure is not None
    assert r_clean[0].failure.name == "unavailable"
    assert r_clean[0].failure.known_bug is True

    # 2. Recorded invalid send (non-JSON Decimal or unknown host) before masked known_bug
    #    in both single act and multi-action round -> unmasked recorded error wins.
    class _OkStore(Host[None, Any, str, None]):
        def open(self, ctx: HostCtx) -> None:
            return None

        def act(self, app: None, action: Any, ctx: HostCtx) -> str:
            return "ok"

    class _RecordedSendTest(Test[int, str]):
        def __init__(self, *, mode: str) -> None:
            self._mode = mode

        def info(self) -> TestInfo:
            return TestInfo(
                id="recorded-send",
                hosts=["store"],
                concurrency=2 if self._mode == "round-decimal" else None,
            )

        def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
            return {"store": _OkStore()}

        def state(self) -> int:
            return 0

        def choices(self, w: World[int]) -> list[Choice[str]]:
            return [Choice.exact("charge")]

        def act(self, w: World[int], action: str) -> None:
            w.state += 1
            if self._mode == "round-decimal":
                if w.state == 2:
                    known_bug("double-charge")
                w.send("store", {"amount": Decimal("2.50")})
            elif self._mode == "act-decimal":
                w.send("store", {"amount": Decimal("2.50")})
                known_bug("double-charge")
            elif self._mode == "act-unknown-host":
                w.send("missing-host", "charge")
                known_bug("double-charge")

    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))
    r_round_dec = _run_requests(
        _RecordedSendTest(mode="round-decimal"),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="charge", schedules=sched2)),
            (3, ActRequest(node="main", now_ns=1_000, action="charge", schedules=sched2)),
            (4, CloseRequest()),
        ],
    )
    assert r_round_dec[0].ok is True
    assert r_round_dec[1].ok is False and r_round_dec[1].failure is not None
    assert r_round_dec[1].failure.known_bug is False
    assert "Decimal" in r_round_dec[1].failure.message

    r_act_dec = _run_requests(
        _RecordedSendTest(mode="act-decimal"),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="charge")),
            (3, CloseRequest()),
        ],
    )
    assert r_act_dec[0].ok is True
    assert r_act_dec[1].ok is False and r_act_dec[1].failure is not None
    assert r_act_dec[1].failure.known_bug is False
    assert "Decimal" in r_act_dec[1].failure.message

    r_act_host = _run_requests(
        _RecordedSendTest(mode="act-unknown-host"),
        [
            (1, _open_req()),
            (2, ActRequest(node="main", now_ns=1_000, action="charge")),
            (3, CloseRequest()),
        ],
    )
    assert r_act_host[0].ok is True
    assert r_act_host[1].ok is False
    assert r_act_host[1].failure is None or r_act_host[1].failure.known_bug is False
    msg_host = (
        r_act_host[1].failure.message
        if r_act_host[1].failure is not None
        else (r_act_host[1].error.message if r_act_host[1].error is not None else "")
    )
    assert "missing-host" in msg_host


