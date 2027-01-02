"""Cross-language wire conformance tests pinned to crates/tear-protocol golden frames."""

from __future__ import annotations

import base64
import json

import pytest

from tear_host.json_codec import encode_json
from tear_host.wire import (
    MAX_ID,
    MAX_PCT_DEPTH,
    PROTOCOL_VERSION,
    UNSET,
    ActRequest,
    CheckRequest,
    ChoicesRequest,
    ChoicesResult,
    CloseRequest,
    CoverRequirement,
    DescribeRequest,
    DescribeResult,
    DoneEntry,
    EnvCommand,
    ErrorKind,
    Event,
    EvictRequest,
    ExactChoiceWire,
    FailureWire,
    FrameReassembler,
    GeneratedChoiceWire,
    Hello,
    Label,
    Limits,
    NodeInfo,
    OpenCall,
    OpenRequest,
    ProtocolError,
    ProtocolErrorKind,
    ReplayDecision,
    ReplaySchedule,
    Reply,
    ReplyError,
    ReplyRequest,
    ScheduleDecision,
    ScheduleKind,
    ScheduleLog,
    SendCommand,
    ServiceReplyCommand,
    SettleRequest,
    StepSchedules,
    StrategySchedule,
    StreamDecisions,
    TestInfo,
    TurnRequest,
    check_cover,
    check_labels,
    check_reply_labels,
    decode_choices_result,
    decode_describe_result,
    decode_hello,
    decode_reassembled_reply,
    decode_reassembled_request,
    decode_reply,
    decode_request,
    encode_choices_result,
    encode_chunked_frame,
    encode_describe_result,
    encode_hello,
    encode_reply,
    encode_request,
    encode_test_info,
    extract_reply_id,
)

U64_MAX = (1 << 64) - 1


def _call(call_id: str) -> OpenCall:
    return OpenCall(
        id=call_id,
        service="llm",
        method="POST",
        path="/v1/chat",
        headers={
            "content-type": "application/json",
            "x-many": ["a", "b"],
        },
        body={"text": "hi"},
        started=True,
    )


# ---------------------------------------------------------------------------
# Hello handshake
# ---------------------------------------------------------------------------


def test_hello_exact_bytes_and_validation() -> None:
    assert encode_hello(Hello.host("main")) == b'{"v":4,"hello":"host","name":"main"}\n'
    assert encode_hello(Hello.host("api")) == b'{"v":4,"hello":"host","name":"api"}\n'
    assert (
        encode_hello(Hello.host("api", token="0a1b"))
        == b'{"v":4,"hello":"host","name":"api","token":"0a1b"}\n'
    )

    h1 = decode_hello(b'{"v":4,"hello":"host","name":"main"}\n')
    assert h1 == Hello(name="main", token=None, v=PROTOCOL_VERSION, hello="host")

    h2 = decode_hello(b'{"v":4,"hello":"host","name":"api","token":"0a1b"}\n')
    assert h2 == Hello(name="api", token="0a1b", v=PROTOCOL_VERSION, hello="host")

    for bad in [
        b'{"v":3,"hello":"host","name":"main"}',
        b'{"v":4,"hello":"driver","name":"main"}',
        b'{"v":4,"hello":"model","name":"api"}',
        b'{"v":4,"hello":"host","name":"api","token":3}',
        b'{"v":4,"hello":"host","name":"api","token":""}',
        b'{"v":4,"hello":"host","name":"api","token":null}',
        b'{"v":4,"hello":"host","name":"api","extra":1}',
    ]:
        with pytest.raises(ProtocolError):
            decode_hello(bad)


# ---------------------------------------------------------------------------
# Requests — byte-for-byte pinned to crates/tear-protocol/src/wire.rs & tests/wire.rs
# ---------------------------------------------------------------------------


def test_requests_encode_in_exact_wire_field_order_and_round_trip() -> None:
    open_req = OpenRequest(
        seed=U64_MAX,
        now_ns=1_767_225_600_000_000_000,
        nodes=["tui"],
        urls={"server": "http://server.tear.test"},
        data_dir="/tmp/d",
        shared_dir="/tmp/s",
        record_dir="/tmp/r",
        test="rare-path-ts",
        bug="abort_drops_commit",
        restart=False,
    )
    assert encode_request(1, open_req) == (
        b'{"v":4,"id":1,"op":"open","seed":"18446744073709551615",'
        b'"nowNs":"1767225600000000000","nodes":["tui"],'
        b'"urls":{"server":"http://server.tear.test"},"dataDir":"/tmp/d",'
        b'"sharedDir":"/tmp/s","recordDir":"/tmp/r","test":"rare-path-ts",'
        b'"bug":"abort_drops_commit","restart":false}\n'
    )

    assert encode_request(2, DescribeRequest()) == b'{"v":4,"id":2,"op":"describe"}\n'

    act_req = ActRequest(
        node="tui",
        now_ns=5,
        action={"kind": "type", "text": "hi"},
        schedules=StepSchedules(
            runtime=StrategySchedule(strategy=ScheduleKind.PCT, seed=9, points=8)
        ),
    )
    assert encode_request(3, act_req) == (
        b'{"v":4,"id":3,"op":"act","node":"tui","nowNs":"5",'
        b'"action":{"kind":"type","text":"hi"},'
        b'"schedules":{"runtime":{"strategy":"pct","seed":"9","points":8}}}\n'
    )

    turn_timers = TurnRequest(node="server", now_ns=6, timers=True)
    assert encode_request(4, turn_timers) == (
        b'{"v":4,"id":4,"op":"turn","node":"server","nowNs":"6",'
        b'"timers":true,"schedules":{}}\n'
    )

    choices_req = ChoicesRequest(now_ns=5, calls=[_call("llm#1")])
    assert encode_request(5, choices_req) == (
        b'{"v":4,"id":5,"op":"choices","nowNs":"5","calls":[{"id":"llm#1",'
        b'"service":"llm","method":"POST","path":"/v1/chat",'
        b'"headers":{"content-type":"application/json","x-many":["a","b"]},'
        b'"body":{"text":"hi"},"started":true}]}\n'
    )

    check_req = CheckRequest(now_ns=6, calls=[_call("llm#2")])
    assert encode_request(6, check_req) == (
        b'{"v":4,"id":6,"op":"check","nowNs":"6","calls":[{"id":"llm#2",'
        b'"service":"llm","method":"POST","path":"/v1/chat",'
        b'"headers":{"content-type":"application/json","x-many":["a","b"]},'
        b'"body":{"text":"hi"},"started":true}]}\n'
    )

    reply_req = ReplyRequest(node="app", now_ns=7, calls=[_call("llm#1")])
    assert encode_request(8, reply_req) == (
        b'{"v":4,"id":8,"op":"reply","node":"app","nowNs":"7","calls":[{"id":"llm#1",'
        b'"service":"llm","method":"POST","path":"/v1/chat",'
        b'"headers":{"content-type":"application/json","x-many":["a","b"]},'
        b'"body":{"text":"hi"},"started":true}]}\n'
    )

    settle_req = SettleRequest(node="do:Inventory/a", now_ns=7)
    assert encode_request(9, settle_req) == (
        b'{"v":4,"id":9,"op":"settle","node":"do:Inventory/a","nowNs":"7"}\n'
    )

    evict_req = EvictRequest(node="do:Inventory/a", now_ns=8)
    assert encode_request(10, evict_req) == (
        b'{"v":4,"id":10,"op":"evict","node":"do:Inventory/a","nowNs":"8"}\n'
    )

    assert encode_request(7, CloseRequest()) == b'{"v":4,"id":7,"op":"close"}\n'

    for req in [
        open_req,
        DescribeRequest(),
        act_req,
        turn_timers,
        choices_req,
        check_req,
        reply_req,
        settle_req,
        evict_req,
        CloseRequest(),
    ]:
        raw = encode_request(7, req)
        decoded_id, decoded_req = decode_request(raw)
        assert decoded_id == 7
        assert decoded_req == req
        assert encode_request(7, decoded_req) == raw


def test_open_optional_fields_wire_order_and_strict_nulls() -> None:
    req = OpenRequest(
        seed=3,
        now_ns=9,
        nodes=["client"],
        urls={},
        data_dir="/t/client",
        shared_dir="/t/shared",
        record_dir="/rec/client",
        test="rare-path-ts",
        bug=None,
        restart=True,
    )
    assert encode_request(1, req) == (
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],'
        b'"urls":{},"dataDir":"/t/client","sharedDir":"/t/shared",'
        b'"recordDir":"/rec/client","test":"rare-path-ts","bug":null,"restart":true}\n'
    )

    plain = OpenRequest(
        seed=3,
        now_ns=9,
        nodes=["client"],
        urls={},
        data_dir="/t/client",
        bug=None,
        restart=True,
    )
    wire = encode_request(2, plain)
    assert b"sharedDir" not in wire
    assert b"recordDir" not in wire
    assert b'"test"' not in wire
    _, back = decode_request(wire)
    assert back == plain

    for bad in [
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],"urls":{},"dataDir":"/t/client","sharedDir":null,"bug":null,"restart":true}',
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],"urls":{},"dataDir":"/t/client","recordDir":null,"bug":null,"restart":true}',
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],"urls":{},"dataDir":"/t/client","test":null,"bug":null,"restart":true}',
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],"urls":{},"dataDir":"/t/client","test":"","bug":null,"restart":true}',
        b'{"v":4,"id":1,"op":"open","seed":"3","nowNs":"9","nodes":["client"],"urls":{},"dataDir":"/t/client","bug":"","restart":true}',
        b'{"v":4,"id":3,"op":"act","node":"client","nowNs":"0","action":null,"schedules":{},"sharedDir":"/t/shared"}',
        b'{"v":4,"id":3,"op":"act","node":"client","nowNs":"0","action":null,"schedules":{},"recordDir":"/rec/client"}',
        b'{"v":4,"id":3,"op":"act","node":"client","nowNs":"0","action":null,"schedules":{},"test":"x"}',
    ]:
        with pytest.raises(ProtocolError):
            decode_request(bad)


def test_db_schedules_and_decisions_pin_exact_wire_bytes() -> None:
    act = ActRequest(
        node="app",
        now_ns=5,
        action=None,
        schedules=StepSchedules(
            db=StrategySchedule(strategy=ScheduleKind.PCT, seed=9, points=8)
        ),
    )
    req_wire = (
        b'{"v":4,"id":3,"op":"act","node":"app","nowNs":"5","action":null,'
        b'"schedules":{"db":{"strategy":"pct","seed":"9","points":8}}}\n'
    )
    assert encode_request(3, act) == req_wire
    req_id, back_req = decode_request(req_wire)
    assert req_id == 3
    assert encode_request(3, back_req) == req_wire

    decisions = StreamDecisions(
        platform=ScheduleLog(),
        runtime=ScheduleLog(),
        db=ScheduleLog(
            decisions=[ScheduleDecision(pick=1, runnable=["1000001", "2000001"])],
            labels={
                "1000001": "c1: UPDATE accounts",
                "2000001": "c2: UPDATE accounts",
            },
            forced=0,
        ),
    )
    reply = Reply.quiet(3)
    reply.decisions = decisions
    reply_wire = (
        b'{"v":4,"id":3,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{},'
        b'"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0},"db":{"decisions":[{"pick":1,'
        b'"runnable":["1000001","2000001"]}],"labels":{"1000001":"c1: UPDATE accounts",'
        b'"2000001":"c2: UPDATE accounts"},"forced":0}},"nodes":[]}\n'
    )
    assert encode_reply(reply) == reply_wire
    back_reply = decode_reply(reply_wire)
    assert back_reply.decisions == decisions
    assert encode_reply(back_reply) == reply_wire

    # Empty db log is omitted completely
    quiet = encode_reply(Reply.quiet(4))
    assert b'"db"' not in quiet
    assert quiet == (
        b'{"v":4,"id":4,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{},'
        b'"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0}},"nodes":[]}\n'
    )

    # Pick out of bounds is refused
    bad_pick = reply_wire.replace(
        b'"pick":1,"runnable":["1000001","2000001"]',
        b'"pick":2,"runnable":["1000001","2000001"]',
    )
    with pytest.raises(ProtocolError):
        decode_reply(bad_pick)


def test_schedule_log_labels_sort_by_utf8_bytes() -> None:
    bmp = "\ue000"
    astral = "\U0001f600"
    reply = Reply.quiet(3)
    reply.decisions = StreamDecisions(
        db=ScheduleLog(labels={astral: "astral", bmp: "bmp"})
    )
    encoded = encode_reply(reply).decode("utf-8")
    assert f'"labels":{{"{bmp}":"bmp","{astral}":"astral"}}' in encoded


def test_pct_schedule_depth_bounds_and_unknown_schedule_fields() -> None:
    ok_line = (
        f'{{"v":4,"id":1,"op":"act","node":"app","nowNs":"5","action":null,'
        f'"schedules":{{"runtime":{{"strategy":"pct","seed":"9","depth":{MAX_PCT_DEPTH},"points":8}}}}}}'
    ).encode("utf-8")
    _, req = decode_request(ok_line)
    assert isinstance(req, ActRequest)
    assert isinstance(req.schedules.runtime, StrategySchedule)
    assert req.schedules.runtime.depth == MAX_PCT_DEPTH

    for bad_depth in (0, MAX_PCT_DEPTH + 1, 2_147_483_648, 4_294_967_295):
        bad_line = (
            f'{{"v":4,"id":1,"op":"act","node":"app","nowNs":"5","action":null,'
            f'"schedules":{{"runtime":{{"strategy":"pct","seed":"9","depth":{bad_depth}}}}}}}'
        ).encode("utf-8")
        with pytest.raises(ProtocolError, match="depth"):
            decode_request(bad_line)

    for stream in ("platform", "runtime", "db"):
        for bad_sched in [
            '{"strategy":"pct","seed":"9","dpeth":3}',
            '{"strategy":"random","seed":"9","replay":[]}',
            '{"replay":[{"at":0,"pick":1}],"calls":2,"seed":"9"}',
            '{"replay":[{"at":0,"pick":1,"among":["a","b"],"nth":1,"label":"a"}]}',
            '{"strategy":"chaos","seed":"9"}',
            '{"strategy":"pct","seed":"9","points":0}',
            '{"replay":[],"calls":0}',
        ]:
            line = (
                f'{{"v":4,"id":1,"op":"act","node":"app","nowNs":"5","action":null,'
                f'"schedules":{{"{stream}":{bad_sched}}}}}'
            ).encode("utf-8")
            with pytest.raises(ProtocolError):
                decode_request(line)


def test_turn_delivered_messages_and_replay_schedules() -> None:
    delivered = {
        "seq": "41",
        "conn": "tui/1",
        "from": "tui",
        "to": "server",
        "kind": "request",
        "method": "POST",
        "url": "http://server.tear.test/session/s1/message",
        "headers": {"content-type": "application/json"},
        "body": {"text": '{"text":"hi"}'},
    }
    req = TurnRequest(
        node="server",
        now_ns=1_767_225_600_000_000_000,
        deliver=delivered,
        schedules=StepSchedules(
            platform=ReplaySchedule.default_order(),
            runtime=ReplaySchedule(
                replay=[
                    ReplayDecision(at=0, pick=1, among=["log", "metrics"], nth=2),
                    ReplayDecision(at=4_294_967_295, pick=2),
                ],
                calls=2,
            ),
        ),
    )
    wire = encode_request(11, req)
    req_id, back = decode_request(wire)
    assert req_id == 11
    assert back == req
    assert encode_request(11, back) == wire


def test_refused_malformed_requests() -> None:
    assert decode_request(f'{{"v":4,"id":{MAX_ID},"op":"describe"}}'.encode())[0] == MAX_ID

    for bad in [
        f'{{"v":4,"id":{MAX_ID + 1},"op":"describe"}}',
        '{"v":4,"id":1,"op":"describe","id":2}',
        '{"v":2,"id":1,"op":"close"}',
        '{"v":3,"id":1,"op":"describe"}',
        '{"v":4,"id":1,"op":"close","node":"a"}',
        '{"v":4,"id":1,"op":"settle","node":"a","nowNs":5}',
        '{"v":4,"id":1,"op":"settle","node":"a","nowNs":"05"}',
        '{"v":4,"id":1,"op":"settle","nowNs":"5"}',
        '{"v":4,"id":1,"op":"settle","node":"a"}',
        '{"v":4,"id":1,"op":"turn","node":"a","nowNs":"5","schedules":{}}',
        '{"v":4,"id":1,"op":"turn","node":"a","nowNs":"5","timers":false,"schedules":{}}',
        '{"v":4,"id":1,"op":"turn","node":"a","nowNs":"5","deliver":null,"schedules":{}}',
        '{"v":4,"id":1,"op":"turn","node":"a","nowNs":"5","deliver":{},"timers":true,"schedules":{}}',
        '{"v":4,"id":1,"op":"act","node":"a","nowNs":"5","action":1,"schedules":{"later":{}}}',
        '{"v":4,"id":1,"op":"act","node":"","nowNs":"5","action":null,"schedules":{}}',
        '{"v":4,"id":1,"op":"act","node":"a","nowNs":"5","action":null}',
        '{"v":4,"id":1,"op":"act","node":"a","nowNs":"5","schedules":{}}',
        '{"v":4,"id":1,"op":"open","seed":"1","nowNs":"1","nodes":["a","a"],"urls":{},"dataDir":"","bug":null,"restart":false}',
        '{"v":4,"id":1,"op":"open","seed":"1","nowNs":"1","nodes":["a"],"urls":{},"dataDir":"","restart":false}',
        '{"v":4,"id":1,"op":"wat"}',
        '{"v":4,"id":1,"op":"turn","node":"a","nowNs":"5","timers":true,"schedules":{},"due":[]}',
        '{"v":4,"id":1,"op":"describe","node":"a"}',
        '{"v":4,"id":1,"op":"describe","nowNs":"1"}',
        '{"v":4,"id":1,"op":"choices","calls":[]}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1"}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1","calls":null}',
        '{"v":4,"id":1,"op":"check","nowNs":"1","calls":[],"serviceAction":null}',
        '{"v":4,"id":1,"op":"reply","node":"app","nowNs":"5"}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1","calls":[{"id":"","service":"llm","method":"POST","path":"/","headers":{},"body":null,"started":false}]}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1","calls":[{"id":"llm#1","service":"llm","method":"POST","path":"/","headers":{"x":["a"]},"body":null,"started":false}]}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1","calls":[{"id":"llm#1","service":"llm","method":"POST","path":"/","headers":{},"body":{"a":-0.0},"started":false}]}',
        '{"v":4,"id":1,"op":"choices","nowNs":"1","calls":[{"id":"llm#1","service":"llm","method":"POST","path":"/","headers":{},"body":null,"started":false},{"id":"llm#1","service":"llm","method":"POST","path":"/","headers":{},"body":null,"started":false}]}',
        '{"v":4,"id":1,"op":"check","nowNs":"1","calls":[],"calls":[]}',
        r'{"v":4,"id":1,"op":"act","node":"app","nowNs":"1","action":{"a":1,"\u0061":2},"schedules":{}}',
    ]:
        with pytest.raises(ProtocolError):
            decode_request(bad.encode("utf-8"))


# ---------------------------------------------------------------------------
# Replies — byte-for-byte pinned to crates/tear-protocol/src/wire.rs, v4.rs & labels.rs
# ---------------------------------------------------------------------------


def test_replies_decode_strictly_and_encode_back_byte_for_byte() -> None:
    rich_wire = (
        b'{"v":4,"id":12,"ok":true,"result":{"submitted":true},"idle":true,'
        b'"out":[{"conn":"tui/1","from":"tui","to":"server","kind":"request",'
        b'"method":"POST","url":"http://server.tear.test/x","headers":{},"body":null}],'
        b'"nextTimerNs":null,"timers":{"tui":"1767225600250000000","b":null},'
        b'"events":[{"node":"tui","name":"submitted","tNs":"1767225600000000000","data":null}],'
        b'"done":[{"id":3,"result":null},{"id":4,"error":"gone"}],'
        b'"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[{"pick":1,"runnable":["1","2"]}],'
        b'"labels":{"1":"log","2":"metrics"},"forced":2}},'
        b'"nodes":[{"name":"do:A/x"}],"state":{"committed":1}}\n'
    )
    reply = decode_reply(rich_wire)
    assert reply.ok is True
    assert reply.result == {"submitted": True}
    assert reply.timers == {"tui": 1_767_225_600_250_000_000, "b": None}
    assert reply.events[0].data is None
    assert reply.done[0] == DoneEntry.from_result(3, None)
    assert reply.done[1] == DoneEntry.from_error(4, "gone")
    assert reply.nodes == [NodeInfo(name="do:A/x")]
    assert reply.state == {"committed": 1}
    assert encode_reply(reply) == rich_wire

    failed_wire = (
        b'{"v":4,"id":1,"ok":false,"error":{"kind":"unhooked-time","message":"Date.now"},'
        b'"idle":true,"out":[],"nextTimerNs":"7","timers":{},"events":[],"done":[],'
        b'"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0}},"nodes":[],"state":null}\n'
    )
    failed = decode_reply(failed_wire)
    assert failed.ok is False
    assert failed.error is not None
    assert failed.error.kind is ErrorKind.UNHOOKED_TIME
    assert failed.state is None
    assert encode_reply(failed) == failed_wire

    asserted_wire = (
        b'{"v":4,"id":9,"ok":false,"error":{"kind":"assert",'
        b'"message":"committed-agrees: 1 != 2","stack":"at check (test.ts:9:3)",'
        b'"failure":{"name":"committed-agrees","message":"1 != 2","expected":2,'
        b'"observed":1,"pattern":{"committed":2},"knownBug":true,"issue":"TICKET-1"}},'
        b'"idle":true,"out":[],"nextTimerNs":null,"timers":{},"events":[],"done":[],'
        b'"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0}},"nodes":[],"state":{"committed":1}}\n'
    )
    asserted = decode_reply(asserted_wire)
    assert asserted.failure is not None
    assert asserted.failure.name == "committed-agrees"
    assert asserted.failure.known_bug is True
    assert asserted.failure.issue == "TICKET-1"
    assert encode_reply(asserted) == asserted_wire

    # Phase on ReplyError
    phase_reply = Reply.failed(
        6,
        ReplyError(kind=ErrorKind.DEFECT, message="state.n is invalid", phase="state"),
    )
    phase_wire = encode_reply(phase_reply)
    assert b'"error":{"kind":"defect","message":"state.n is invalid","phase":"state"}' in phase_wire
    assert decode_reply(phase_wire) == phase_reply

    # Stack on failed reply and failed done entry
    thrown_wire = (
        b'{"v":4,"id":1,"ok":false,"error":{"kind":"defect","message":"TypeError: boom",'
        b'"stack":"at start (app.ts:3:9)"},"idle":true,"out":[],"nextTimerNs":null,'
        b'"timers":{},"events":[],"done":[{"id":4,"error":"RangeError: late",'
        b'"stack":"at act (app.ts:7:11)"}],"decisions":{"platform":{"decisions":[],'
        b'"forced":0},"runtime":{"decisions":[],"forced":0}},"nodes":[]}\n'
    )
    thrown = decode_reply(thrown_wire)
    assert thrown.error is not None and thrown.error.stack == "at start (app.ts:3:9)"
    assert thrown.done[0].stack == "at act (app.ts:7:11)"
    assert encode_reply(thrown) == thrown_wire

    # Commands after nodes, before nowNs/state/labels
    acted_wire = (
        b'{"v":4,"id":5,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{},'
        b'"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0}},"nodes":[],'
        b'"commands":[{"serviceReply":{"service":"llm","call":"llm#1","part":{"kind":"end"}}},'
        b'{"env":{"kind":"advance","by":{"ms":10}}},'
        b'{"send":{"host":"edge","action":{"kind":"ping"},"id":"edge#1"}}],'
        b'"state":{"n":1}}\n'
    )
    acted = decode_reply(acted_wire)
    assert acted.commands == [
        ServiceReplyCommand(service="llm", call="llm#1", part={"kind": "end"}),
        EnvCommand(action={"kind": "advance", "by": {"ms": 10}}),
        SendCommand(host="edge", action={"kind": "ping"}, id="edge#1"),
    ]
    assert encode_reply(acted) == acted_wire

    # All 10 ErrorKinds round-trip
    for kind in ErrorKind:
        failure = FailureWire(message="boom") if kind is ErrorKind.ASSERT else None
        r = Reply.failed(1, ReplyError(kind=kind, message="msg", failure=failure))
        assert decode_reply(encode_reply(r)) == r


def test_unset_distinguishes_omitted_from_null() -> None:
    # Event without data vs Event with data=None
    r_omitted = Reply.quiet(1)
    r_omitted.events = [Event(node="app", name="tick", t_ns=1)]
    assert b'"data"' not in encode_reply(r_omitted)
    assert decode_reply(encode_reply(r_omitted)).events[0].data is UNSET

    r_null = Reply.quiet(1)
    r_null.events = [Event(node="app", name="tick", t_ns=1, data=None)]
    assert b'"data":null' in encode_reply(r_null)
    assert decode_reply(encode_reply(r_null)).events[0].data is None

    # FailureWire expected omitted vs null
    f_omitted = FailureWire(message="m")
    r1 = Reply.failed(1, ReplyError(kind=ErrorKind.ASSERT, message="m", failure=f_omitted))
    assert b'"expected"' not in encode_reply(r1)
    assert decode_reply(encode_reply(r1)).failure.expected is UNSET  # type: ignore[union-attr]

    f_null = FailureWire(message="m", expected=None, observed=1)
    r2 = Reply.failed(1, ReplyError(kind=ErrorKind.ASSERT, message="m", failure=f_null))
    assert b'"expected":null' in encode_reply(r2)
    assert decode_reply(encode_reply(r2)).failure.expected is None  # type: ignore[union-attr]

    # Reply state omitted vs null
    assert b'"state"' not in encode_reply(Reply.quiet(1))
    r_state_null = Reply.quiet(1)
    r_state_null.state = None
    assert b'"state":null' in encode_reply(r_state_null)
    assert decode_reply(encode_reply(r_state_null)).state is None


def test_refused_malformed_replies_and_commands() -> None:
    tail = (
        '"idle":true,"out":[],"nextTimerNs":null,"timers":{},"events":[],"done":[],'
        '"decisions":{"platform":{"decisions":[],"forced":0},'
        '"runtime":{"decisions":[],"forced":0}},"nodes":[]}'
    )
    good = '{"v":4,"id":1,"ok":true,' + tail
    assert decode_reply(good.encode("utf-8")).ok is True
    assert extract_reply_id(good.encode("utf-8")) == 1

    for bad in [
        '{"v":2,"id":1,"ok":true,' + tail,
        '{"v":4,"id":1,"ok":true,"snapshot":{},' + tail,
        '{"v":4,"id":1,"ok":true,"result":1,"pending":true,' + tail,
        '{"v":4,"id":1,"ok":false,' + tail,
        '{"v":4,"id":1,"ok":false,"result":1,"error":{"kind":"defect","message":"x"},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"oops","message":"x"},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"assert","message":"x"},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"defect","message":"x","failure":{"message":"y"}},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"assert","message":"x","failure":{"message":"y","knownBug":false}},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"assert","message":"x","failure":{"message":"y","issue":""}},' + tail,
        '{"v":4,"id":1,"ok":false,"error":{"kind":"defect","message":"x","stack":null},' + tail,
        '{"v":4,"id":1,"ok":true,"error":null,' + tail,
        '{"v":4,"id":1,"ok":true,"state":null,"state":{},' + tail,
        '{"v":4,"id":1,"ok":true,"state":{"a":-0.0},' + tail,
        r'{"v":4,"id":1,"ok":true,"result":{"\u005f_proto__":"x"},' + tail,
        good.replace('"nextTimerNs":null', '"nextTimerNs":5'),
        good.replace('"nextTimerNs":null,', ""),
        good.replace('"idle":true', '"idle":false'),
        good.replace('"timers":{}', '"timers":{"a":"01"}'),
        good.replace('"done":[]', '"done":[{"id":1}]'),
        good.replace('"done":[]', '"done":[{"id":1,"result":1,"stack":"s"}]'),
        good.replace('"done":[]', '"done":[{"id":1,"error":"e","stack":null}]'),
        good.replace('"done":[]', '"done":[{"id":1,"error":null,"result":1}]'),
        good.replace(
            '"runtime":{"decisions":[],"forced":0}',
            '"runtime":{"decisions":[{"pick":2,"runnable":["a","b"]}],"forced":0}',
        ),
        good.replace(
            '"runtime":{"decisions":[],"forced":0}',
            '"runtime":{"decisions":[],"lables":{},"forced":0}',
        ),
        "Listening on 3000",
    ]:
        with pytest.raises(ProtocolError):
            decode_reply(bad.encode("utf-8"))

    head = (
        '{"v":4,"id":3,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{},'
        '"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},'
        '"runtime":{"decisions":[],"forced":0}},"nodes":[]'
    )
    for bad_cmd in [
        ',"commands":[{"send":{"host":"","action":null,"id":"x"}}]',
        ',"commands":[{"send":{"host":"h","action":null,"id":""}}]',
        ',"commands":[{"send":{"host":"h","action":null,"id":"x","extra":1}}]',
        ',"commands":[{"serviceReply":{"service":"","call":"c","part":null}}]',
        ',"commands":[{"serviceReply":{"service":"s","call":"","part":null}}]',
        ',"commands":[{"serviceReply":{"service":"s","call":"c","part":null,"extra":1}}]',
        ',"commands":[{"env":null}]',
        ',"commands":[{"env":{"kind":""}}]',
        ',"commands":[{"env":{"by":1}}]',
        ',"commands":[{}]',
        ',"commands":[{"other":{}}]',
        ',"commands":[{"send":{"host":"h","action":null,"id":"x"},"env":{"kind":"advance"}}]',
        ',"commands":[{"send":{"host":"h","action":null,"id":"x"}},{"send":{"host":"h","action":null,"id":"x"}}]',
        ',"commands":null',
    ]:
        with pytest.raises(ProtocolError):
            decode_reply((head + bad_cmd + "}").encode("utf-8"))


# ---------------------------------------------------------------------------
# Labels & Cover (pinned to crates/tear-protocol/tests/labels.rs)
# ---------------------------------------------------------------------------


def test_labels_round_trip_cross_language_and_validation() -> None:
    lines = [
        b'{"v":4,"id":7,"ok":true,"result":{"ok":true},"idle":true,"out":[],"nextTimerNs":null,"timers":{},"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},"runtime":{"decisions":[],"forced":0}},"nodes":[],"labels":[{"tag":"rewrite-interrupted"},{"tag":"phase-b","category":"phase"}]}\n',
        b'{"v":4,"id":10,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{"app":null},"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},"runtime":{"decisions":[],"forced":0}},"nodes":[],"state":{"ok":true},"labels":[{"tag":"rewrite-interrupted"},{"tag":"phase-b","category":"phase"}]}\n',
        b'{"v":4,"id":7,"ok":true,"idle":true,"out":[],"nextTimerNs":null,"timers":{},"events":[],"done":[],"decisions":{"platform":{"decisions":[],"forced":0},"runtime":{"decisions":[],"forced":0}},"nodes":[],"commands":[{"send":{"host":"edge","action":{"kind":"ping"},"id":"edge#1"}}],"nowNs":"9","labels":[{"tag":"rewrite-interrupted"},{"tag":"phase-b","category":"phase"}]}\n',
    ]
    for wire in lines:
        decoded = decode_reply(wire)
        assert decoded.labels == [
            Label.event("rewrite-interrupted"),
            Label.in_category("phase", "phase-b"),
        ]
        assert encode_reply(decoded) == wire
        check_reply_labels("check", decoded)
        check_reply_labels("open", decoded)
        with pytest.raises(ProtocolError):
            check_reply_labels("act", decoded)

    # 64 unique labels allowed (including same tag in second category)
    sixty_four = [Label.event(f"l{i}") for i in range(63)] + [
        Label.in_category("phase", "l0")
    ]
    check_labels(sixty_four)
    r = Reply.quiet(1)
    r.labels = sixty_four
    assert len(decode_reply(encode_reply(r)).labels) == 64

    # Invalid label sets rejected by decoder
    base = json.loads(encode_reply(Reply.quiet(1)).decode("utf-8"))
    for bad_labels in [
        [{"tag": ""}],
        [{"tag": "x" * 1025}],
        [{"tag": "x", "category": ""}],
        [{"tag": "x", "category": "c" * 257}],
        [{"tag": "x", "category": "events"}],
        [{"tag": "x", "category": None}],
        [{"tag": "x", "extra": 1}],
        [{"category": "phase"}],
        [{"tag": "x"}, {"tag": "x"}],
        [{"tag": f"l{i}"} for i in range(65)],
        {"tag": "x"},
    ]:
        frame = dict(base)
        frame["labels"] = bad_labels
        with pytest.raises(ProtocolError):
            decode_reply((json.dumps(frame) + "\n").encode("utf-8"))

    # Failed replies cannot carry labels
    failed = Reply.failed(1, ReplyError(kind=ErrorKind.ASSERT, message="nope", failure=FailureWire(message="nope")))
    failed.labels = [Label.event("x")]
    with pytest.raises(ProtocolError):
        encode_reply(failed)
    failed_wire = (
        b'{"v":4,"id":1,"ok":false,"error":{"kind":"defect","message":"nope"},'
        b'"idle":true,"out":[],"nextTimerNs":null,"timers":{},"events":[],"done":[],'
        b'"decisions":{"platform":{"decisions":[],"forced":0},'
        b'"runtime":{"decisions":[],"forced":0}},"nodes":[],"labels":[{"tag":"x"}]}\n'
    )
    with pytest.raises(ProtocolError):
        decode_reply(failed_wire)


# ---------------------------------------------------------------------------
# DescribeResult & ChoicesResult
# ---------------------------------------------------------------------------


def test_describe_and_choices_results_strict_round_trip() -> None:
    desc_wire = (
        '{"tests":[{"id":"rare-path-ts","description":"six deep","maxSteps":24,'
        '"bug":"abort_drops_commit","services":["llm"],"hosts":["client","edge"],'
        '"concurrency":3,"allowPending":true,"processes":2,'
        '"cover":[{"label":"b","minPercent":0.0},{"label":"a","minPercent":12.5}]},'
        '{"id":"plain","hosts":["app"]}]}'
    )
    desc = decode_describe_result(desc_wire)
    assert isinstance(desc, DescribeResult)
    assert desc.tests[0].process_count() == 2
    assert desc.tests[1].process_count() == 1
    assert encode_json(encode_describe_result(desc)) == desc_wire

    # Integer 0 for minPercent decodes to 0.0 and encodes as 0.0
    desc_int_zero = decode_describe_result(
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"b","minPercent":0}]}]}'
    )
    assert desc_int_zero.tests[0].cover == [CoverRequirement(label="b", min_percent=0.0)]
    assert (
        encode_json(encode_test_info(desc_int_zero.tests[0]))
        == '{"id":"t","hosts":["app"],"cover":[{"label":"b","minPercent":0.0}]}'
    )

    # Empty cover is omitted on encode
    assert encode_json(
        encode_test_info(TestInfo(id="t", hosts=["app"], cover=[]))
    ) == '{"id":"t","hosts":["app"]}'

    check_cover([CoverRequirement(label="a", min_percent=50.0)])

    for bad_desc in [
        '{"tests":[{"id":""}]}',
        '{"tests":[{"id":"a","hosts":["h"]},{"id":"a","hosts":["h"]}]}',
        '{"tests":[{"id":"a","hosts":["h"],"maxSteps":0}]}',
        '{"tests":[{"id":"a","hosts":["h"],"bug":""}]}',
        '{"tests":[{"id":"a","hosts":["h"],"services":[""]}]}',
        '{"tests":[{"id":"a"}]}',
        '{"tests":[{"id":"a","hosts":[]}]}',
        '{"tests":[{"id":"a","hosts":[""]}]}',
        '{"tests":[{"id":"a","hosts":["h","h"]}]}',
        '{"tests":[{"id":"a","hosts":["h"],"concurrency":0}]}',
        '{"tests":[{"id":"a","hosts":["h"],"concurrency":1}]}',
        '{"tests":[{"id":"a","hosts":["h"],"processes":0}]}',
        '{"tests":[{"id":"a","hosts":["h"],"rounds":0}]}',
        '{"tests":[],"x":1}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"","minPercent":1}]}]}',
        f'{{"tests":[{{"id":"t","hosts":["app"],"cover":[{{"label":"{"x" * 1025}","minPercent":1}}]}}]}}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a","minPercent":-1}]}]}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a","minPercent":101}]}]}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a","minPercent":1},{"label":"a","minPercent":2}]}]}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a","minPercent":"5"}]}]}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a"}]}]}',
        '{"tests":[{"id":"t","hosts":["app"],"cover":[{"label":"a","minPercent":1,"x":1}]}]}',
    ]:
        with pytest.raises(ProtocolError):
            decode_describe_result(bad_desc)

    choices_wire = (
        '{"choices":[{"weight":3,"action":{"op":"Commit"}},'
        '{"name":"note","gen":{"kind":"string","charset":"alphanumeric"}},'
        '{"weight":1,"action":null}]}'
    )
    choices = decode_choices_result(choices_wire)
    assert choices == ChoicesResult(
        choices=[
            ExactChoiceWire(action={"op": "Commit"}, weight=3),
            GeneratedChoiceWire(
                name="note", gen={"kind": "string", "charset": "alphanumeric"}
            ),
            ExactChoiceWire(action=None, weight=1),
        ]
    )
    assert encode_json(encode_choices_result(choices)) == choices_wire

    for bad_choices in [
        '{"choices":[{"weight":0,"action":1}]}',
        '{"choices":[{"action":1,"gen":{}}]}',
        '{"choices":[{"name":"x","gen":null}]}',
        '{"choices":[{"name":"x","gen":[1]}]}',
        '{"choices":[{"name":"x"}]}',
        '{"choices":[{}]}',
        '{"choices":[{"name":"","gen":{}}]}',
    ]:
        with pytest.raises(ProtocolError):
            decode_choices_result(bad_choices)


# ---------------------------------------------------------------------------
# Limits, Stray Output, Chunking/Reassembly, and extract_reply_id
# ---------------------------------------------------------------------------


def test_frame_limits_and_stray_output() -> None:
    limits = Limits(max_frame_bytes=64, max_depth=3)
    long_line = ('{"v":4,"id":1,"op":"close","x":"' + "a" * 80 + '"}').encode("utf-8")
    with pytest.raises(ProtocolError) as exc_large:
        decode_request(long_line, limits)
    assert exc_large.value.kind is ProtocolErrorKind.FRAME_TOO_LARGE

    with pytest.raises(ProtocolError) as exc_deep:
        decode_request(b'{"a":[[[[1]]]]}', limits)
    assert exc_deep.value.kind is ProtocolErrorKind.FRAME_TOO_DEEP

    with pytest.raises(ProtocolError) as exc_stray:
        decode_reply(b"Listening on 3000\n", limits)
    assert exc_stray.value.kind is ProtocolErrorKind.STRAY_OUTPUT


def test_chunked_frames_round_trip_and_reject_malformed_chunks() -> None:
    limits = Limits(max_frame_bytes=200, max_depth=64)
    big_act = ActRequest(
        node="app",
        now_ns=5,
        action={"payload": "x" * 500},
        schedules=StepSchedules(),
    )
    frame = encode_request(42, big_act)
    assert len(frame) > limits.max_frame_bytes

    chunks = encode_chunked_frame(frame, stream_id=42, limits=limits)
    assert len(chunks) >= 3
    assert all(len(c) <= limits.max_frame_bytes for c in chunks)

    # Reassemble out of order to verify seq indexing
    reassembler = FrameReassembler(limits=limits)
    assert reassembler.push_line(chunks[1]) is None
    assert reassembler.in_flight_count == 1
    assert reassembler.push_line(chunks[0]) is None
    out = None
    for chunk in chunks[2:]:
        out = reassembler.push_line(chunk)
    assert out == frame
    assert reassembler.in_flight_count == 0
    reassembler.check_eof()

    req_id, decoded = decode_reassembled_request(out, limits)
    assert req_id == 42
    assert decoded == big_act

    # Reassembled reply skips single-frame byte limit
    big_reply = Reply.with_result(9, {"blob": "y" * 500})
    reply_frame = encode_reply(big_reply)
    reply_chunks = encode_chunked_frame(reply_frame, stream_id=9, limits=limits)
    r_out = None
    for chunk in reply_chunks:
        r_out = reassembler.push_line(chunk)
    assert r_out == reply_frame
    assert decode_reassembled_reply(r_out, limits) == big_reply

    # Small frame passes through unchunked
    small = encode_request(1, DescribeRequest())
    assert encode_chunked_frame(small, stream_id=1, limits=limits) == [small]
    assert reassembler.push_line(small) == small

    # Truncated stream at EOF raises
    partial_r = FrameReassembler(limits=limits)
    assert partial_r.push_line(chunks[0]) is None
    with pytest.raises(ProtocolError, match="truncated chunked frame"):
        partial_r.check_eof()

    # Reject bad chunk envelopes: invalid base64, total=0, seq>=total, duplicate seq,
    # changed total, empty multi-chunk payload, exceeding max_reassembled_bytes
    for bad_chunk in [
        b'{"v":4,"chunk":{"id":"1","seq":0,"total":0,"data":"AA=="}}\n',
        b'{"v":4,"chunk":{"id":"1","seq":2,"total":2,"data":"AA=="}}\n',
        b'{"v":4,"chunk":{"id":"1","seq":0,"total":1,"data":"!!!not-b64!"}}\n',
        b'{"v":4,"chunk":{"id":"1","seq":0,"total":1,"data":"A=A="}}\n',
        b'{"v":4,"chunk":{"id":"1","seq":0,"total":2,"data":""}}\n',
        b'{"v":3,"chunk":{"id":"1","seq":0,"total":1,"data":"AA=="}}\n',
    ]:
        with pytest.raises(ProtocolError):
            FrameReassembler(limits=limits).push_line(bad_chunk)

    # Duplicate seq
    dup_r = FrameReassembler(limits=limits)
    c0 = b'{"v":4,"chunk":{"id":"7","seq":0,"total":2,"data":"YWJj"}}\n'
    assert dup_r.push_line(c0) is None
    with pytest.raises(ProtocolError, match="duplicate seq"):
        dup_r.push_line(c0)

    # Changed total
    chg_r = FrameReassembler(limits=limits)
    assert chg_r.push_line(c0) is None
    c1_bad = b'{"v":4,"chunk":{"id":"7","seq":1,"total":3,"data":"ZGVm"}}\n'
    with pytest.raises(ProtocolError, match="changed total"):
        chg_r.push_line(c1_bad)

    # Exceeds max_reassembled_bytes
    cap_r = FrameReassembler(limits=limits, max_reassembled_bytes=4)
    p0 = base64.b64encode(b"123").decode("ascii")
    p1 = base64.b64encode(b"456").decode("ascii")
    assert cap_r.push_line(
        f'{{"v":4,"chunk":{{"id":"8","seq":0,"total":2,"data":"{p0}"}}}}\n'.encode()
    ) is None
    with pytest.raises(ProtocolError) as exc_cap:
        cap_r.push_line(
            f'{{"v":4,"chunk":{{"id":"8","seq":1,"total":2,"data":"{p1}"}}}}\n'.encode()
        )
    assert exc_cap.value.kind is ProtocolErrorKind.FRAME_TOO_LARGE


def test_extract_reply_id() -> None:
    assert extract_reply_id(b'{"v":4,"id":17,"op":"wat"}\n') == 17
    assert extract_reply_id(b'{"v":4,"id":0,"op":"act","action":-0.0}\n') == 0
    assert extract_reply_id(f'{{"id":{MAX_ID}}}'.encode()) == MAX_ID
    assert extract_reply_id(f'{{"id":{MAX_ID + 1}}}'.encode()) is None
    assert extract_reply_id(b'{"id":1,"id":2}') is None
    assert extract_reply_id(b'{"id":true}') is None
    assert extract_reply_id(b'{"id":-1}') is None
    assert extract_reply_id(b'{"id":"1"}') is None
    assert extract_reply_id(b"not json") is None
    assert extract_reply_id(b"\xff\xfe") is None


def test_extract_reply_id_ignores_nested_duplicate_id_keys() -> None:
    nested_dup = (
        b'{"v":4,"id":42,"op":"act","node":"main","nowNs":"1",'
        b'"action":{"id":1,"id":2},"schedules":{}}\n'
    )
    assert extract_reply_id(nested_dup) == 42
    # Deeply nested duplicate id still preserves unambiguous top-level id.
    deep_dup = b'{"v":4,"id":7,"payload":[{"nested":{"id":1,"id":2}}]}\n'
    assert extract_reply_id(deep_dup) == 7
    # Top-level duplicate id is still rejected as ambiguous.
    top_dup = b'{"v":4,"id":42,"id":43,"action":{"id":1}}\n'
    assert extract_reply_id(top_dup) is None
