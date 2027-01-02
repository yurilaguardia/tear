from __future__ import annotations

from collections.abc import Sequence
import struct

from .types import (
    Atom,
    CoreError,
    FailureOrigin,
    PlainTape,
    Span,
    SpanKind,
    assert_u32,
    assert_u64,
)

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_F64 = struct.Struct("<d")
_SPAN = struct.Struct("<BII")
_ATOM = struct.Struct("<QQQ")


def sanitize_utf8(value: str) -> str:
    """Replace lone surrogates so diagnostic strings remain valid UTF-8 for FFI."""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="backslashreplace").decode("utf-8")


class Writer:
    __slots__ = ("_buf",)

    def __init__(self) -> None:
        self._buf = bytearray()

    def reset(self) -> Writer:
        self._buf.clear()
        return self

    def bytes(self) -> bytes:
        return bytes(self._buf)

    def buffer(self) -> bytearray:
        return self._buf

    def __len__(self) -> int:
        return len(self._buf)

    def u8(self, value: int) -> Writer:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:
            raise CoreError(f"u8 out of range [0, 255]: {value!r}")
        self._buf.append(value)
        return self

    def bool(self, value: bool) -> Writer:
        self._buf.append(1 if value else 0)
        return self

    def u32(self, value: int) -> Writer:
        assert_u32(value, "u32")
        self._buf.extend(_U32.pack(value))
        return self

    def count(self, value: int) -> Writer:
        return self.u32(value)

    def u64(self, value: int) -> Writer:
        assert_u64(value, "u64")
        self._buf.extend(_U64.pack(value))
        return self

    def f64(self, value: float) -> Writer:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CoreError(f"f64 expected float, got {value!r}")
        self._buf.extend(_F64.pack(float(value)))
        return self

    def str(self, value: str) -> Writer:
        encoded = value.encode("utf-8")
        self.count(len(encoded))
        self._buf.extend(encoded)
        return self

    def raw(self, data: bytes | bytearray | memoryview) -> Writer:
        self.count(len(data))
        self._buf.extend(data)
        return self

    def opt_str(self, value: str | None) -> Writer:
        if value is None:
            self.bool(False)
        else:
            self.bool(True)
            self.str(value)
        return self

    def opt_u64(self, value: int | None) -> Writer:
        if value is None:
            self.bool(False)
        else:
            self.bool(True)
            self.u64(value)
        return self

    def origin(self, origin: FailureOrigin) -> Writer:
        self.str(origin.property)
        self.str(origin.operator)
        self.str(origin.verdict)
        return self

    def spans(self, spans: Sequence[Span]) -> Writer:
        self.count(len(spans))
        for s in spans:
            self._buf.extend(_SPAN.pack(int(s.kind), s.start, s.end))
        return self


class Reader:
    __slots__ = ("_data", "_pos", "_len")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self._data = memoryview(data)
        self._pos = 0
        self._len = len(self._data)

    def _take(self, n: int) -> memoryview:
        end = self._pos + n
        if end > self._len:
            raise CoreError("tear-pbt-core message ends too soon")
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk

    def u8(self) -> int:
        if self._pos >= self._len:
            raise CoreError("tear-pbt-core message ends too soon")
        val = self._data[self._pos]
        self._pos += 1
        return val

    def bool(self) -> bool:
        val = self.u8()
        if val == 0:
            return False
        if val == 1:
            return True
        raise CoreError(f"invalid flag {val}")

    def u32(self) -> int:
        return _U32.unpack(self._take(4))[0]

    def count(self) -> int:
        return self.u32()

    def u64(self) -> int:
        return _U64.unpack(self._take(8))[0]

    def f64(self) -> float:
        return _F64.unpack(self._take(8))[0]

    def str(self) -> str:
        n = self.count()
        try:
            return bytes(self._take(n)).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CoreError("a string is not UTF-8") from exc

    def raw_bytes(self) -> bytes:
        n = self.count()
        return bytes(self._take(n))

    def opt_str(self) -> str | None:
        return self.str() if self.bool() else None

    def opt_u32(self) -> int | None:
        return self.u32() if self.bool() else None

    def origin(self) -> FailureOrigin:
        return FailureOrigin(property=self.str(), operator=self.str(), verdict=self.str())

    def spans(self) -> list[Span]:
        n = self.count()
        out: list[Span] = []
        for _ in range(n):
            kind_raw, start, end = _SPAN.unpack(self._take(9))
            try:
                kind = SpanKind(kind_raw)
            except ValueError as exc:
                raise CoreError(f"Invalid SpanKind value: {kind_raw}") from exc
            out.append(Span(kind=kind, start=start, end=end))
        return out

    def inline_tape(self) -> PlainTape:
        n = self.count()
        atoms: list[Atom] = []
        for _ in range(n):
            value, width, toward = _ATOM.unpack(self._take(24))
            atoms.append(Atom(value=value, width=width, shrink_toward=toward))
        return PlainTape(atoms=atoms, spans=self.spans())
