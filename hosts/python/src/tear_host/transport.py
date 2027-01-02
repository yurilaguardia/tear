"""Host protocol v4 transports: channel selection, dialing, and bounded line framing."""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any, BinaryIO, Protocol

from .wire import DEFAULT_MAX_FRAME_BYTES, Hello, encode_hello

DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
MAX_CONNECT_TIMEOUT_SECONDS = 24.0 * 60.0 * 60.0
_READ_CHUNK_SIZE = 64 * 1024
_ASCII_WHITESPACE = b" \t\n\r\x0b\x0c"


class FrameTooLargeError(OSError):
    """Raised when an incoming wire line exceeds the configured frame byte limit."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"a frame is longer than {limit} bytes")


@dataclass(frozen=True, slots=True)
class TcpTarget:
    """A loopback TCP dial target."""

    host: str
    port: int

    def __str__(self) -> str:
        if ":" in self.host:
            return f"[{self.host}]:{self.port}"
        return f"{self.host}:{self.port}"


@dataclass(frozen=True, slots=True)
class UnixTarget:
    """A Unix domain socket dial target."""

    path: str

    def __str__(self) -> str:
        return self.path


HostTarget = TcpTarget | UnixTarget


def _is_windows_drive_prefix(text: str) -> bool:
    return (
        len(text) >= 2
        and text[0].isascii()
        and text[0].isalpha()
        and text[1] == ":"
    )


def _names_path(text: str) -> bool:
    return (
        "/" in text
        or "\\" in text
        or text.startswith(".")
        or text.startswith("~")
        or _is_windows_drive_prefix(text)
    )


def _names_host_port(text: str) -> bool:
    colon = text.rfind(":")
    if colon <= 0 or colon == len(text) - 1:
        return False
    port_text = text[colon + 1 :]
    return bool(port_text) and all("0" <= ch <= "9" for ch in port_text)


def _resolve_loopback_host(raw: str, host: str) -> str:
    if host.lower() == "localhost":
        return "127.0.0.1"
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f'target "{raw}": a host dials a loopback address only '
            f"(127.0.0.1:PORT, [::1]:PORT or localhost:PORT); "
            f"reach another machine with adb reverse or a tunnel"
        ) from exc
    if not addr.is_loopback:
        raise ValueError(
            f'target "{raw}": a host dials a loopback address only '
            f"(127.0.0.1:PORT, [::1]:PORT or localhost:PORT); "
            f"reach another machine with adb reverse or a tunnel"
        )
    return host


def _parse_host_port(raw: str, text: str) -> TcpTarget:
    if not text:
        raise ValueError(f"not a TCP address: {raw}")
    if text.startswith("["):
        close = text.find("]")
        if close < 0:
            raise ValueError(f"not a TCP address: {raw}")
        if close + 1 >= len(text) or text[close + 1] != ":":
            raise ValueError(f"not a TCP address: {raw} (expected [IPV6]:PORT)")
        host = text[1:close]
        if not host:
            raise ValueError(f"not a TCP address: {raw}")
        port_text = text[close + 2 :]
    else:
        colon = text.rfind(":")
        if colon <= 0:
            raise ValueError(f"not a TCP address: {raw}")
        if colon == len(text) - 1:
            raise ValueError(f"not a TCP address: {raw} (missing a TCP port)")
        host = text[:colon]
        port_text = text[colon + 1 :]

    if not port_text or not all("0" <= ch <= "9" for ch in port_text):
        raise ValueError(
            f'not a TCP address: {raw}: "{port_text}" is not a TCP port (0-65535)'
        )
    port = int(port_text)
    if port < 0 or port > 65535:
        raise ValueError(
            f'not a TCP address: {raw}: "{port_text}" is not a TCP port (0-65535)'
        )
    return TcpTarget(host=_resolve_loopback_host(raw, host), port=port)


def parse_target(raw: str) -> HostTarget:
    """Parse a dial target into a loopback TcpTarget or a UnixTarget."""
    text = raw.strip()
    if not text:
        raise ValueError("a target must not be empty")
    if text.startswith("unix://"):
        path = text[len("unix://") :]
        if not path:
            raise ValueError(f"a unix:// target needs a path: {raw}")
        return UnixTarget(path=path)

    tcp = text[:6].lower() == "tcp://"
    body = text[6:] if tcp else text
    rest = body[:-1] if body.endswith("/") else body

    if not tcp and (_names_path(rest) or not _names_host_port(rest)):
        return UnixTarget(path=body)
    return _parse_host_port(raw, rest)


def parse_channel_fds(raw: str | None) -> tuple[int, int] | None:
    """Parse TEAR_CHANNEL_FDS ('r,w') into a pair of non-negative file descriptors."""
    if raw is None:
        return None
    parts = raw.split(",")
    if len(parts) != 2:
        return None
    left = parts[0].strip()
    right = parts[1].strip()
    if not left or not right:
        return None
    if not (all("0" <= ch <= "9" for ch in left) and all("0" <= ch <= "9" for ch in right)):
        return None
    return int(left), int(right)


class BoundedLineReader:
    """Read newline-delimited frames from a binary stream without unbounded buffering."""

    def __init__(
        self,
        stream: BinaryIO,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    ) -> None:
        if max_frame_bytes < 0:
            raise ValueError("max_frame_bytes must be non-negative")
        self._stream = stream
        self.max_frame_bytes = max_frame_bytes
        self._max_line_bytes = max_frame_bytes + 2
        self._buf = bytearray()
        self._chunk = b""
        self._pos = 0
        self._eof = False

    def _fill(self) -> None:
        read1 = getattr(self._stream, "read1", None)
        if callable(read1):
            data = read1(_READ_CHUNK_SIZE)
        else:
            data = self._stream.read(_READ_CHUNK_SIZE)
        if not data:
            self._eof = True
            self._chunk = b""
            self._pos = 0
            return
        self._chunk = bytes(data)
        self._pos = 0

    def _discard_line(self) -> None:
        while True:
            nl = self._chunk.find(b"\n", self._pos)
            if nl >= 0:
                self._pos = nl + 1
                return
            self._pos = len(self._chunk)
            if self._eof:
                return
            try:
                self._fill()
            except OSError:
                self._eof = True
                return
            if self._eof and self._pos >= len(self._chunk):
                return

    def _append_segment(self, segment: bytes) -> None:
        if not segment:
            return
        if len(self._buf) + len(segment) > self._max_line_bytes:
            self._buf.clear()
            self._discard_line()
            raise FrameTooLargeError(self.max_frame_bytes)
        self._buf.extend(segment)

    def _finish_line(self) -> bytes:
        raw = bytes(self._buf)
        self._buf.clear()
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if len(raw) > self.max_frame_bytes:
            raise FrameTooLargeError(self.max_frame_bytes)
        return raw

    def read_line(self) -> bytes | None:
        """Return the next non-empty line (without trailing \\r\\n or \\n), or None at EOF."""
        while True:
            if self._pos >= len(self._chunk):
                if self._eof:
                    if not self._buf:
                        return None
                    line = self._finish_line()
                    if not line.strip(_ASCII_WHITESPACE):
                        return None
                    return line
                self._fill()
                continue

            nl = self._chunk.find(b"\n", self._pos)
            if nl >= 0:
                segment = self._chunk[self._pos : nl]
                self._pos = nl + 1
                if len(self._buf) + len(segment) > self._max_line_bytes:
                    self._buf.clear()
                    raise FrameTooLargeError(self.max_frame_bytes)
                self._buf.extend(segment)
                line = self._finish_line()
                if not line.strip(_ASCII_WHITESPACE):
                    continue
                return line

            segment = self._chunk[self._pos :]
            self._pos = len(self._chunk)
            self._append_segment(segment)


class Duplex(Protocol):
    """Bidirectional frame transport interface."""

    @property
    def description(self) -> str: ...

    def read_line(self) -> bytes | None: ...

    def write(self, data: bytes) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class StreamDuplex:
    """Duplex frame transport backed by a binary input stream and output stream."""

    def __init__(
        self,
        reader: BinaryIO,
        writer: BinaryIO,
        *,
        description: str = "",
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        close_streams: bool = True,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._input = reader
        self._output = writer
        self._reader = BoundedLineReader(reader, max_frame_bytes=max_frame_bytes)
        self._description = description
        self._close_streams = close_streams
        self._on_close = on_close
        self._closed = False

    @property
    def description(self) -> str:
        return self._description

    def read_line(self) -> bytes | None:
        return self._reader.read_line()

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        total = len(view)
        written = 0
        while written < total:
            n = self._output.write(view[written:])
            if n is None:
                break
            if n == 0:
                raise OSError("short write on protocol channel")
            written += n

    def flush(self) -> None:
        self._output.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._output.flush()
        except OSError:
            pass
        if self._close_streams:
            for stream in (self._input, self._output):
                try:
                    stream.close()
                except OSError:
                    pass
        if self._on_close is not None:
            try:
                self._on_close()
            except OSError:
                pass

    def __enter__(self) -> StreamDuplex:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _resolve_connect_timeout(
    env: MutableMapping[str, str], explicit: float | None
) -> float:
    if explicit is not None:
        return explicit
    raw = env.get("TEAR_CONNECT_TIMEOUT_MS")
    if raw is None:
        return DEFAULT_CONNECT_TIMEOUT_SECONDS
    text = raw.strip()
    if not text or not all("0" <= ch <= "9" for ch in text):
        return DEFAULT_CONNECT_TIMEOUT_SECONDS
    ms = int(text)
    if ms <= 0:
        return DEFAULT_CONNECT_TIMEOUT_SECONDS
    return min(ms / 1000.0, MAX_CONNECT_TIMEOUT_SECONDS)


def _connect_tcp(
    target: TcpTarget,
    *,
    hello_name: str | None,
    hello_token: str | None,
    max_frame_bytes: int,
    connect_timeout: float,
) -> StreamDuplex:
    family = socket.AF_INET6 if ":" in target.host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass
        sock.settimeout(connect_timeout)
        sock.connect((target.host, target.port))
        sock.settimeout(None)
        if hello_name is not None:
            sock.sendall(
                encode_hello(Hello.host(hello_name, token=hello_token or None))
            )
        reader = sock.makefile("rb")
        writer = sock.makefile("wb")
    except BaseException:
        try:
            sock.close()
        except OSError:
            pass
        raise
    return StreamDuplex(
        reader,
        writer,
        description=f"tcp {target}",
        max_frame_bytes=max_frame_bytes,
        close_streams=True,
        on_close=sock.close,
    )


def _connect_unix(
    target: UnixTarget,
    *,
    hello_name: str | None,
    hello_token: str | None,
    max_frame_bytes: int,
) -> StreamDuplex:
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise OSError("Unix sockets are unavailable on this platform")
    sock = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        sock.connect(target.path)
        if hello_name is not None:
            sock.sendall(
                encode_hello(Hello.host(hello_name, token=hello_token or None))
            )
        reader = sock.makefile("rb")
        writer = sock.makefile("wb")
    except BaseException:
        try:
            sock.close()
        except OSError:
            pass
        raise
    return StreamDuplex(
        reader,
        writer,
        description=f"unix {target.path}",
        max_frame_bytes=max_frame_bytes,
        close_streams=True,
        on_close=sock.close,
    )


def dial_transport(
    target: str,
    host_name: str = "main",
    token: str | None = None,
    *,
    send_hello: bool = True,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
) -> StreamDuplex:
    """Connect to a loopback TCP address or Unix socket path, sending a Hello line."""
    parsed = parse_target(target)
    hello_name = host_name if send_hello else None
    hello_token = (token or None) if send_hello else None
    if isinstance(parsed, TcpTarget):
        return _connect_tcp(
            parsed,
            hello_name=hello_name,
            hello_token=hello_token,
            max_frame_bytes=max_frame_bytes,
            connect_timeout=connect_timeout,
        )
    return _connect_unix(
        parsed,
        hello_name=hello_name,
        hello_token=hello_token,
        max_frame_bytes=max_frame_bytes,
    )


def open_transport(
    env: MutableMapping[str, str] | None = None,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    connect_timeout: float | None = None,
) -> StreamDuplex:
    """Open the protocol channel selected by the environment, in protocol v4 precedence order."""
    environ = os.environ if env is None else env

    if "TEAR_CHANNEL_FDS" in environ:
        raw = environ.pop("TEAR_CHANNEL_FDS")
        fds = parse_channel_fds(raw)
        if fds is None:
            raise ValueError(f'TEAR_CHANNEL_FDS is not two descriptors: "{raw}"')
        read_fd, write_fd = fds
        reader: BinaryIO | None = None
        try:
            os.set_inheritable(read_fd, False)
            os.set_inheritable(write_fd, False)
            reader = os.fdopen(read_fd, "rb")
            writer = os.fdopen(write_fd, "wb")
        except OSError as exc:
            if reader is not None:
                try:
                    reader.close()
                except OSError:
                    pass
            raise OSError(
                f"TEAR_CHANNEL_FDS names descriptors {read_fd},{write_fd}, "
                f"which this process can't open: {exc}"
            ) from exc
        return StreamDuplex(
            reader,
            writer,
            description=f"fds {read_fd},{write_fd}",
            max_frame_bytes=max_frame_bytes,
            close_streams=True,
        )

    if "TEAR_CHANNEL_ADDR" in environ:
        raw = environ.pop("TEAR_CHANNEL_ADDR")
        try:
            parsed = parse_target(raw)
        except ValueError as exc:
            raise ValueError(
                f'TEAR_CHANNEL_ADDR "{raw}" is not a loopback TCP address: {exc}'
            ) from exc
        if not isinstance(parsed, TcpTarget):
            raise ValueError(
                f'TEAR_CHANNEL_ADDR "{raw}" is not a loopback TCP address'
            )
        timeout = _resolve_connect_timeout(environ, connect_timeout)
        try:
            return _connect_tcp(
                parsed,
                hello_name=None,
                hello_token=None,
                max_frame_bytes=max_frame_bytes,
                connect_timeout=timeout,
            )
        except OSError as exc:
            raise OSError(
                f'TEAR_CHANNEL_ADDR "{raw}" could not connect: {exc}'
            ) from exc

    if "TEAR_SOCKET" in environ:
        raw = environ.pop("TEAR_SOCKET")
        host_name = environ.get("TEAR_HOST") or "main"
        token = environ.pop("TEAR_SOCKET_TOKEN", None)
        if token == "":
            token = None
        timeout = _resolve_connect_timeout(environ, connect_timeout)
        return dial_transport(
            raw,
            host_name=host_name,
            token=token,
            send_hello=True,
            max_frame_bytes=max_frame_bytes,
            connect_timeout=timeout,
        )

    return StreamDuplex(
        sys.stdin.buffer,
        sys.stdout.buffer,
        description="stdio",
        max_frame_bytes=max_frame_bytes,
        close_streams=False,
    )


__all__ = [
    "BoundedLineReader",
    "DEFAULT_CONNECT_TIMEOUT_SECONDS",
    "Duplex",
    "FrameTooLargeError",
    "HostTarget",
    "StreamDuplex",
    "TcpTarget",
    "UnixTarget",
    "dial_transport",
    "open_transport",
    "parse_channel_fds",
    "parse_target",
]
