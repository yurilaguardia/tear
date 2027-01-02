"""Tests for host protocol v4 transports, target parsing, and bounded line reading."""

from __future__ import annotations

import io
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from tear_host.transport import (
    BoundedLineReader,
    FrameTooLargeError,
    StreamDuplex,
    TcpTarget,
    UnixTarget,
    dial_transport,
    open_transport,
    parse_channel_fds,
    parse_target,
)
from tear_host.wire import Hello, decode_hello


# ---------------------------------------------------------------------------
# Target & channel fd parsing
# ---------------------------------------------------------------------------


def test_parse_target_tcp_vs_unix_path_rules() -> None:
    assert parse_target("127.0.0.1:9000") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("127.0.0.1:9000/") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("tcp://127.0.0.1:9000") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("TCP://127.0.0.1:9000/") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("127.0.0.2:4321") == TcpTarget("127.0.0.2", 4321)
    assert parse_target("localhost:9000") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("LOCALHOST:9000") == TcpTarget("127.0.0.1", 9000)
    assert parse_target("[::1]:9000") == TcpTarget("::1", 9000)
    assert parse_target("tcp://[::1]:9000") == TcpTarget("::1", 9000)

    # Path rules: /, \, leading ., leading ~, Windows drive prefix -> Unix path
    assert parse_target("/tmp/my-host.sock") == UnixTarget("/tmp/my-host.sock")
    assert parse_target("/tmp/tear:1") == UnixTarget("/tmp/tear:1")
    assert parse_target(r"D:\tmp\tear:1") == UnixTarget(r"D:\tmp\tear:1")
    assert parse_target("C:tear:9000") == UnixTarget("C:tear:9000")
    assert parse_target("./tear:9000") == UnixTarget("./tear:9000")
    assert parse_target("~tear:9000") == UnixTarget("~tear:9000")
    assert parse_target("unix:///tmp/my.sock") == UnixTarget("/tmp/my.sock")
    assert parse_target("host.sock") == UnixTarget("host.sock")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "unix://",
        "0.0.0.0:9000",
        "[::]:9000",
        "192.168.1.1:9000",
        "10.0.0.1:9000",
        "example.com:9000",
        "tcp://example.com:9000",
        "tcp://127.0.0.1",
        "tcp://127.0.0.1:",
        "tcp://127.0.0.1:abc",
        "127.0.0.1:65536",
        "tcp://[::1]",
        "tcp://[::1",
        "tcp://[]:9000",
        "127.00.0.1:9000",
    ],
)
def test_parse_target_rejects_non_loopback_and_invalid_tcp(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_target(bad)


def test_parse_channel_fds() -> None:
    assert parse_channel_fds("3,4") == (3, 4)
    assert parse_channel_fds("0, 4") == (0, 4)
    for bad in [None, "", "3", "3,", ",4", "a,4", "-1,4", "+3,4", "3,4,5"]:
        assert parse_channel_fds(bad) is None


# ---------------------------------------------------------------------------
# BoundedLineReader
# ---------------------------------------------------------------------------


def test_bounded_line_reader_line_endings_whitespace_eof_and_non_utf8() -> None:
    raw = b'\n   \r\n{"a":1}\r\n\t \n{"b":2}\n\xff\xfe\n{"c":3}'
    reader = BoundedLineReader(io.BytesIO(raw), max_frame_bytes=64)
    assert reader.read_line() == b'{"a":1}'
    assert reader.read_line() == b'{"b":2}'
    assert reader.read_line() == b"\xff\xfe"
    assert reader.read_line() == b'{"c":3}'
    assert reader.read_line() is None
    assert reader.read_line() is None


def test_bounded_line_reader_enforces_limit_without_unbounded_buffering() -> None:
    limit = 32
    exact = b"a" * limit + b"\r\n"
    over_single = b"b" * (limit + 1) + b"\n"
    after = b'{"ok":true}\n'

    reader = BoundedLineReader(io.BytesIO(exact + over_single + after), max_frame_bytes=limit)
    assert reader.read_line() == b"a" * limit
    with pytest.raises(FrameTooLargeError) as exc_info:
        reader.read_line()
    assert exc_info.value.limit == limit
    # Next read starts cleanly at the following frame boundary
    assert reader.read_line() == b'{"ok":true}'
    assert reader.read_line() is None

    # Huge line spanning multiple 64 KiB chunks fails immediately and discards rest
    huge = b"z" * (200_000) + b"\n" + b'{"after":1}\n'
    reader2 = BoundedLineReader(io.BytesIO(huge), max_frame_bytes=128)
    with pytest.raises(FrameTooLargeError):
        reader2.read_line()
    assert reader2.read_line() == b'{"after":1}'


# ---------------------------------------------------------------------------
# Real channels: TEAR_CHANNEL_FDS, TEAR_CHANNEL_ADDR, TEAR_SOCKET (TCP & Unix), stdio
# ---------------------------------------------------------------------------


def test_open_transport_channel_fds_pipes_cloexec_and_env_cleanup() -> None:
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    # Start inheritable so we prove open_transport sets them non-inheritable (FD_CLOEXEC)
    os.set_inheritable(req_r, True)
    os.set_inheritable(rep_w, True)
    env = {"TEAR_CHANNEL_FDS": f"{req_r},{rep_w}"}

    duplex = open_transport(env)
    try:
        assert "TEAR_CHANNEL_FDS" not in env
        assert os.get_inheritable(req_r) is False
        assert os.get_inheritable(rep_w) is False
        assert duplex.description == f"fds {req_r},{rep_w}"

        os.write(req_w, b'{"v":4,"id":1,"op":"describe"}\n')
        assert duplex.read_line() == b'{"v":4,"id":1,"op":"describe"}'

        duplex.write(b'{"v":4,"id":1,"ok":true}\n')
        duplex.flush()
        assert os.read(rep_r, 4096) == b'{"v":4,"id":1,"ok":true}\n'
    finally:
        duplex.close()
        os.close(req_w)
        os.close(rep_r)


def test_open_transport_channel_fds_refuses_bad_values_without_fallback() -> None:
    for bad in ["", "3", "a,b", "-1,4", "3,4,5"]:
        env = {"TEAR_CHANNEL_FDS": bad}
        with pytest.raises(ValueError, match="TEAR_CHANNEL_FDS"):
            open_transport(env)
        assert "TEAR_CHANNEL_FDS" not in env

    # Unopenable fd numbers must raise OSError naming the fds (never fall through to stdio)
    env = {"TEAR_CHANNEL_FDS": "99998,99999"}
    with pytest.raises(OSError, match="99998,99999"):
        open_transport(env)


def test_open_transport_channel_addr_loopback_tcp_no_hello() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    received: list[bytes] = []

    def serve_one() -> None:
        conn, _ = server.accept()
        with conn:
            conn.sendall(b'{"v":4,"id":1,"op":"describe"}\n')
            data = conn.recv(4096)
            received.append(data)

    t = threading.Thread(target=serve_one, daemon=True)
    t.start()

    env = {"TEAR_CHANNEL_ADDR": f"127.0.0.1:{port}"}
    try:
        with open_transport(env) as duplex:
            assert "TEAR_CHANNEL_ADDR" not in env
            assert duplex.read_line() == b'{"v":4,"id":1,"op":"describe"}'
            duplex.write(b'{"v":4,"id":1,"ok":true}\n')
            duplex.flush()
    finally:
        t.join(timeout=5)
        server.close()

    assert received == [b'{"v":4,"id":1,"ok":true}\n']


def test_open_transport_channel_addr_refuses_invalid_or_non_loopback() -> None:
    for bad in ["", "/tmp/tear.sock", "0.0.0.0:9000", "example.com:9000", "127.0.0.1:abc"]:
        env = {"TEAR_CHANNEL_ADDR": bad}
        with pytest.raises(ValueError, match="TEAR_CHANNEL_ADDR"):
            open_transport(env)
        assert "TEAR_CHANNEL_ADDR" not in env


def test_open_transport_tear_socket_tcp_sends_hello_and_clears_token() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    got_hello: list[Hello] = []

    def serve_one() -> None:
        conn, _ = server.accept()
        with conn, conn.makefile("rb") as reader:
            line = reader.readline()
            got_hello.append(decode_hello(line))
            conn.sendall(b'{"v":4,"id":1,"op":"close"}\n')

    t = threading.Thread(target=serve_one, daemon=True)
    t.start()

    env = {
        "TEAR_SOCKET": f"tcp://localhost:{port}",
        "TEAR_HOST": "worker",
        "TEAR_SOCKET_TOKEN": "8f3c0123456789abcdef0123456789ab",
    }
    try:
        with open_transport(env) as duplex:
            assert "TEAR_SOCKET" not in env
            assert "TEAR_SOCKET_TOKEN" not in env
            assert duplex.read_line() == b'{"v":4,"id":1,"op":"close"}'
    finally:
        t.join(timeout=5)
        server.close()

    assert got_hello == [
        Hello.host("worker", token="8f3c0123456789abcdef0123456789ab")
    ]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires Unix sockets")
def test_dial_transport_unix_socket_with_hello() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="th-") as tmp_dir:
        sock_path = Path(tmp_dir) / "h.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)

        got_hello: list[Hello] = []
        got_reply: list[bytes] = []

        def serve_one() -> None:
            conn, _ = server.accept()
            with conn, conn.makefile("rb") as reader:
                got_hello.append(decode_hello(reader.readline()))
                conn.sendall(b'{"v":4,"id":2,"op":"describe"}\n')
                got_reply.append(reader.readline())

        t = threading.Thread(target=serve_one, daemon=True)
        t.start()

        try:
            with dial_transport(str(sock_path), host_name="edge", token="deadbeef") as duplex:
                assert duplex.read_line() == b'{"v":4,"id":2,"op":"describe"}'
                duplex.write(b'{"v":4,"id":2,"ok":true}\n')
                duplex.flush()
        finally:
            t.join(timeout=5)
            server.close()

        assert got_hello == [Hello.host("edge", token="deadbeef")]
        assert got_reply == [b'{"v":4,"id":2,"ok":true}\n']


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires Unix sockets")
def test_open_transport_tear_socket_unix_default_host_name() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="th-") as tmp_dir:
        sock_path = Path(tmp_dir) / "u.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)

        got_hello: list[Hello] = []

        def serve_one() -> None:
            conn, _ = server.accept()
            with conn, conn.makefile("rb") as reader:
                got_hello.append(decode_hello(reader.readline()))
                conn.sendall(b'{"v":4,"id":1,"op":"close"}\n')

        t = threading.Thread(target=serve_one, daemon=True)
        t.start()

        env = {"TEAR_SOCKET": str(sock_path)}
        try:
            with open_transport(env) as duplex:
                assert "TEAR_SOCKET" not in env
                assert duplex.read_line() == b'{"v":4,"id":1,"op":"close"}'
        finally:
            t.join(timeout=5)
            server.close()

        assert got_hello == [Hello.host("main")]


def test_open_transport_falls_back_to_stdio_when_no_channel_env() -> None:
    duplex = open_transport({})
    assert isinstance(duplex, StreamDuplex)
    assert duplex.description == "stdio"
    assert duplex._input is sys.stdin.buffer
    assert duplex._output is sys.stdout.buffer
    # Closing stdio duplex must not close sys.stdin/sys.stdout
    duplex.close()
    assert not sys.stdin.closed
    assert not sys.stdout.closed


def test_open_transport_precedence_fds_over_addr_and_socket() -> None:
    # TEAR_CHANNEL_FDS wins over TEAR_CHANNEL_ADDR and TEAR_SOCKET (even if invalid)
    env = {
        "TEAR_CHANNEL_FDS": "not-fds",
        "TEAR_CHANNEL_ADDR": "127.0.0.1:9999",
        "TEAR_SOCKET": "/tmp/does-not-exist.sock",
    }
    with pytest.raises(ValueError, match="TEAR_CHANNEL_FDS"):
        open_transport(env)
    assert "TEAR_CHANNEL_ADDR" in env
    assert "TEAR_SOCKET" in env
