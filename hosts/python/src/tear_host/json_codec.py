"""Strict JSON codec and validators for tear host protocol v4."""

from __future__ import annotations

import math
from typing import Any

JsonPrimitive = None | bool | int | float | str
JsonValue = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]

DEFAULT_MAX_DEPTH = 64
U64_MAX = (1 << 64) - 1

_JSON_WHITESPACE = frozenset(" \t\n\r")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_ENCODE_ESCAPES: dict[str, str] = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


class JsonCodecError(ValueError):
    """Raised when JSON input or output violates tear's strict protocol JSON rules."""


class JsonDepthError(JsonCodecError):
    """Raised when JSON nesting exceeds the configured maximum depth."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"frame too deep: nesting exceeds limit {limit}")


def _is_negative_zero(value: float) -> bool:
    return value == 0.0 and math.copysign(1.0, value) < 0.0


def _ensure_str(text: str | bytes) -> str:
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            return bytes(text).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JsonCodecError(f"invalid UTF-8 in JSON input: {exc}") from exc
    if not isinstance(text, str):
        raise JsonCodecError(f"expected str or bytes, got {type(text).__name__}")
    return text


def _check_no_surrogates(s: str, context: str = "JSON string") -> None:
    for ch in s:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise JsonCodecError(f"invalid {context}: lone surrogate U+{code:04X}")


def json_depth(data: bytes | bytearray | memoryview | str) -> int:
    """Count the maximum nesting depth of JSON objects and arrays, ignoring strings."""
    if isinstance(data, str):
        raw = data.encode("utf-8", errors="surrogatepass")
    else:
        raw = bytes(data)

    in_string = False
    escaped = False
    depth = 0
    max_depth = 0

    for b in raw:
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:  # '\\'
                escaped = True
            elif b == 0x22:  # '"'
                in_string = False
        else:
            if b == 0x22:  # '"'
                in_string = True
            elif b == 0x7B or b == 0x5B:  # '{' or '['
                depth += 1
                if depth > max_depth:
                    max_depth = depth
            elif b == 0x7D or b == 0x5D:  # '}' or ']'
                if depth > 0:
                    depth -= 1

    return max_depth


class _StrictJsonParser:
    __slots__ = ("text", "length", "pos", "max_depth")

    def __init__(self, text: str, max_depth: int) -> None:
        self.text = text
        self.length = len(text)
        self.pos = 0
        self.max_depth = max_depth

    def skip_ws(self) -> None:
        text = self.text
        length = self.length
        pos = self.pos
        while pos < length and text[pos] in _JSON_WHITESPACE:
            pos += 1
        self.pos = pos

    def parse(self) -> JsonValue:
        self.skip_ws()
        if self.pos >= self.length:
            raise JsonCodecError("unexpected end of JSON value")
        value = self.parse_value("$", 0)
        self.skip_ws()
        if self.pos != self.length:
            raise JsonCodecError("invalid JSON value: trailing characters")
        return value

    def parse_value(self, path: str, depth: int) -> JsonValue:
        self.skip_ws()
        if self.pos >= self.length:
            raise JsonCodecError("unexpected end of JSON value")
        ch = self.text[self.pos]
        if ch == "{":
            return self.parse_object(path, depth)
        if ch == "[":
            return self.parse_array(path, depth)
        if ch == '"':
            return self.parse_string()
        if ch == "-" or ("0" <= ch <= "9"):
            return self.parse_number(path)
        if ch == "t":
            if self.text.startswith("true", self.pos):
                self.pos += 4
                return True
            raise JsonCodecError("invalid JSON value: expected 'true'")
        if ch == "f":
            if self.text.startswith("false", self.pos):
                self.pos += 5
                return False
            raise JsonCodecError("invalid JSON value: expected 'false'")
        if ch == "n":
            if self.text.startswith("null", self.pos):
                self.pos += 4
                return None
            raise JsonCodecError("invalid JSON value: expected 'null'")
        raise JsonCodecError(f"invalid JSON value at {path}")

    def parse_object(self, path: str, depth: int) -> dict[str, JsonValue]:
        next_depth = depth + 1
        if next_depth > self.max_depth:
            raise JsonDepthError(self.max_depth)
        self.pos += 1  # '{'
        self.skip_ws()
        result: dict[str, JsonValue] = {}
        if self.pos < self.length and self.text[self.pos] == "}":
            self.pos += 1
            return result

        while True:
            self.skip_ws()
            if self.pos >= self.length or self.text[self.pos] != '"':
                raise JsonCodecError("expected string key in JSON object")
            key = self.parse_string()
            key_path = f"{path}.{key}"
            if key in result:
                raise JsonCodecError(f"{key_path}: duplicate JSON object key")
            if key == "__proto__":
                raise JsonCodecError(
                    f"{key_path}: '__proto__' key is forbidden in protocol values"
                )
            self.skip_ws()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise JsonCodecError("expected ':' in JSON object")
            self.pos += 1
            result[key] = self.parse_value(key_path, next_depth)
            self.skip_ws()
            if self.pos >= self.length:
                raise JsonCodecError("expected ',' or '}' in JSON object")
            ch = self.text[self.pos]
            if ch == ",":
                self.pos += 1
                continue
            if ch == "}":
                self.pos += 1
                return result
            raise JsonCodecError("expected ',' or '}' in JSON object")

    def parse_array(self, path: str, depth: int) -> list[JsonValue]:
        next_depth = depth + 1
        if next_depth > self.max_depth:
            raise JsonDepthError(self.max_depth)
        self.pos += 1  # '['
        self.skip_ws()
        result: list[JsonValue] = []
        if self.pos < self.length and self.text[self.pos] == "]":
            self.pos += 1
            return result

        idx = 0
        while True:
            item_path = f"{path}[{idx}]"
            result.append(self.parse_value(item_path, next_depth))
            idx += 1
            self.skip_ws()
            if self.pos >= self.length:
                raise JsonCodecError("expected ',' or ']' in JSON array")
            ch = self.text[self.pos]
            if ch == ",":
                self.pos += 1
                continue
            if ch == "]":
                self.pos += 1
                return result
            raise JsonCodecError("expected ',' or ']' in JSON array")

    def _parse_hex4(self) -> int:
        if self.pos + 4 > self.length:
            raise JsonCodecError("invalid JSON string: truncated unicode escape")
        chunk = self.text[self.pos : self.pos + 4]
        for ch in chunk:
            if ch not in _HEX_DIGITS:
                raise JsonCodecError("invalid JSON string: non-hex unicode escape")
        self.pos += 4
        return int(chunk, 16)

    def parse_string(self) -> str:
        text = self.text
        length = self.length
        self.pos += 1  # opening '"'
        start = self.pos
        parts: list[str] | None = None

        while self.pos < length:
            ch = text[self.pos]
            if ch == '"':
                segment = text[start : self.pos]
                self.pos += 1
                if parts is None:
                    return segment
                parts.append(segment)
                return "".join(parts)
            if ch == "\\":
                if parts is None:
                    parts = []
                if self.pos > start:
                    parts.append(text[start : self.pos])
                self.pos += 1
                if self.pos >= length:
                    raise JsonCodecError("unterminated JSON string escape")
                esc = text[self.pos]
                self.pos += 1
                simple = _SIMPLE_ESCAPES.get(esc)
                if simple is not None:
                    parts.append(simple)
                elif esc == "u":
                    code = self._parse_hex4()
                    if 0xD800 <= code <= 0xDBFF:
                        if (
                            self.pos + 2 > length
                            or text[self.pos] != "\\"
                            or text[self.pos + 1] != "u"
                        ):
                            raise JsonCodecError(
                                "invalid JSON string: lone leading surrogate"
                            )
                        self.pos += 2
                        low = self._parse_hex4()
                        if not (0xDC00 <= low <= 0xDFFF):
                            raise JsonCodecError(
                                "invalid JSON string: invalid trailing surrogate"
                            )
                        codepoint = (
                            0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        )
                        parts.append(chr(codepoint))
                    elif 0xDC00 <= code <= 0xDFFF:
                        raise JsonCodecError(
                            "invalid JSON string: lone trailing surrogate"
                        )
                    else:
                        parts.append(chr(code))
                else:
                    raise JsonCodecError("invalid JSON string escape")
                start = self.pos
                continue
            code = ord(ch)
            if code < 0x20:
                raise JsonCodecError(
                    "invalid JSON string: unescaped control character"
                )
            if 0xD800 <= code <= 0xDFFF:
                raise JsonCodecError("invalid JSON string: lone surrogate")
            self.pos += 1

        raise JsonCodecError("unterminated JSON string")

    def parse_number(self, path: str) -> int | float:
        text = self.text
        length = self.length
        start = self.pos
        neg = False
        if self.pos < length and text[self.pos] == "-":
            neg = True
            self.pos += 1

        if self.pos >= length:
            raise JsonCodecError("invalid JSON value: expected digit in number")

        has_nonzero = False
        ch = text[self.pos]
        if ch == "0":
            self.pos += 1
            if self.pos < length and ("0" <= text[self.pos] <= "9"):
                raise JsonCodecError("invalid JSON value: leading zero in number")
        elif "1" <= ch <= "9":
            has_nonzero = True
            self.pos += 1
            while self.pos < length and ("0" <= text[self.pos] <= "9"):
                self.pos += 1
        else:
            raise JsonCodecError("invalid JSON value: expected digit in number")

        has_frac = False
        if self.pos < length and text[self.pos] == ".":
            has_frac = True
            self.pos += 1
            frac_start = self.pos
            while self.pos < length and ("0" <= text[self.pos] <= "9"):
                if text[self.pos] != "0":
                    has_nonzero = True
                self.pos += 1
            if self.pos == frac_start:
                raise JsonCodecError(
                    "invalid JSON value: expected digit after decimal point"
                )

        has_exp = False
        if self.pos < length and text[self.pos] in ("e", "E"):
            has_exp = True
            self.pos += 1
            if self.pos < length and text[self.pos] in ("+", "-"):
                self.pos += 1
            exp_start = self.pos
            while self.pos < length and ("0" <= text[self.pos] <= "9"):
                self.pos += 1
            if self.pos == exp_start:
                raise JsonCodecError("invalid JSON value: expected digit in exponent")

        if neg and not has_nonzero:
            raise JsonCodecError(
                f"{path}: negative zero (-0) is not preserved across JSON"
            )

        token = text[start : self.pos]
        as_float = float(token)
        if not math.isfinite(as_float):
            raise JsonCodecError(
                f"{path}: non-finite number is not valid protocol JSON"
            )
        if _is_negative_zero(as_float):
            raise JsonCodecError(
                f"{path}: negative zero (-0) is not preserved across JSON"
            )

        if not has_frac and not has_exp:
            return int(token)
        return as_float


def parse_json(text: str | bytes, max_depth: int = DEFAULT_MAX_DEPTH) -> JsonValue:
    """Strictly parse a JSON string or UTF-8 bytes according to tear protocol v4 rules."""
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    decoded = _ensure_str(text)
    return _StrictJsonParser(decoded, max_depth).parse()


def validate_raw_json(value: str | bytes, max_depth: int = DEFAULT_MAX_DEPTH) -> None:
    """Validate raw JSON text against tear's strict protocol JSON rules."""
    parse_json(value, max_depth=max_depth)


def validate_json_value(
    value: Any,
    max_depth: int = DEFAULT_MAX_DEPTH,
    *,
    _path: str = "$",
    _depth: int = 0,
) -> None:
    """Validate an in-memory Python value for strict protocol JSON fidelity."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            ) from exc
        if not math.isfinite(as_float):
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            )
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            )
        if _is_negative_zero(value):
            raise JsonCodecError(
                f"{_path}: negative zero (-0) is not preserved across JSON"
            )
        return
    if isinstance(value, str):
        _check_no_surrogates(value, f"JSON string at {_path}")
        return
    if isinstance(value, list):
        next_depth = _depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        for idx, item in enumerate(value):
            validate_json_value(
                item, max_depth=max_depth, _path=f"{_path}[{idx}]", _depth=next_depth
            )
        return
    if isinstance(value, dict):
        next_depth = _depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonCodecError(
                    f"{_path}: JSON object key must be a string, got {type(key).__name__}"
                )
            _check_no_surrogates(key, f"JSON object key at {_path}")
            key_path = f"{_path}.{key}"
            if key == "__proto__":
                raise JsonCodecError(
                    f"{key_path}: '__proto__' key is forbidden in protocol values"
                )
            validate_json_value(
                item, max_depth=max_depth, _path=key_path, _depth=next_depth
            )
        return
    raise JsonCodecError(
        f"{_path}: value of type {type(value).__name__} is not valid protocol JSON"
    )


def normalize_app_json(
    value: Any,
    max_depth: int = DEFAULT_MAX_DEPTH,
    *,
    _path: str = "$",
    _depth: int = 0,
) -> JsonValue:
    """Normalize an application value into strict protocol JSON (converting -0.0 to 0.0)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        ival = int(value)
        try:
            as_float = float(ival)
        except OverflowError as exc:
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            ) from exc
        if not math.isfinite(as_float):
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            )
        return ival
    if isinstance(value, float):
        fval = float(value)
        if not math.isfinite(fval):
            raise JsonCodecError(
                f"{_path}: non-finite number is not valid protocol JSON"
            )
        if fval == 0.0:
            return 0.0
        return fval
    if isinstance(value, str):
        sval = value if type(value) is str else str.__str__(value)
        _check_no_surrogates(sval, f"JSON string at {_path}")
        return sval
    if isinstance(value, (list, tuple)):
        next_depth = _depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        return [
            normalize_app_json(
                item, max_depth=max_depth, _path=f"{_path}[{idx}]", _depth=next_depth
            )
            for idx, item in enumerate(value)
        ]
    if isinstance(value, dict):
        next_depth = _depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        out: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonCodecError(
                    f"{_path}: JSON object key must be a string, got {type(key).__name__}"
                )
            plain_key = key if type(key) is str else str.__str__(key)
            _check_no_surrogates(plain_key, f"JSON object key at {_path}")
            key_path = f"{_path}.{plain_key}"
            if plain_key == "__proto__":
                raise JsonCodecError(
                    f"{key_path}: '__proto__' key is forbidden in protocol values"
                )
            out[plain_key] = normalize_app_json(
                item, max_depth=max_depth, _path=key_path, _depth=next_depth
            )
        return out
    raise JsonCodecError(
        f"{_path}: value of type {type(value).__name__} is not valid protocol JSON"
    )


def _encode_string(s: str, path: str) -> str:
    out: list[str] = ['"']
    for ch in s:
        escaped = _ENCODE_ESCAPES.get(ch)
        if escaped is not None:
            out.append(escaped)
            continue
        code = ord(ch)
        if code < 0x20:
            out.append(f"\\u{code:04x}")
        elif 0xD800 <= code <= 0xDFFF:
            raise JsonCodecError(
                f"{path}: invalid JSON string: lone surrogate U+{code:04X}"
            )
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _encode_value(value: Any, max_depth: int, path: str, depth: int, out: list[str]) -> None:
    if value is None:
        out.append("null")
        return
    if isinstance(value, bool):
        out.append("true" if value else "false")
        return
    if isinstance(value, int):
        ival = int(value)
        try:
            as_float = float(ival)
        except OverflowError as exc:
            raise JsonCodecError(
                f"{path}: non-finite number is not valid protocol JSON"
            ) from exc
        if not math.isfinite(as_float):
            raise JsonCodecError(
                f"{path}: non-finite number is not valid protocol JSON"
            )
        out.append(str(ival))
        return
    if isinstance(value, float):
        fval = float(value)
        if not math.isfinite(fval):
            raise JsonCodecError(
                f"{path}: non-finite number is not valid protocol JSON"
            )
        if _is_negative_zero(fval):
            raise JsonCodecError(
                f"{path}: negative zero (-0) is not preserved across JSON"
            )
        out.append(repr(fval))
        return
    if isinstance(value, str):
        sval = value if type(value) is str else str.__str__(value)
        out.append(_encode_string(sval, path))
        return
    if isinstance(value, list):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        out.append("[")
        for idx, item in enumerate(value):
            if idx > 0:
                out.append(",")
            _encode_value(item, max_depth, f"{path}[{idx}]", next_depth, out)
        out.append("]")
        return
    if isinstance(value, dict):
        next_depth = depth + 1
        if next_depth > max_depth:
            raise JsonDepthError(max_depth)
        out.append("{")
        first = True
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonCodecError(
                    f"{path}: JSON object key must be a string, got {type(key).__name__}"
                )
            plain_key = key if type(key) is str else str.__str__(key)
            key_path = f"{path}.{plain_key}"
            if plain_key == "__proto__":
                raise JsonCodecError(
                    f"{key_path}: '__proto__' key is forbidden in protocol values"
                )
            if not first:
                out.append(",")
            first = False
            out.append(_encode_string(plain_key, key_path))
            out.append(":")
            _encode_value(item, max_depth, key_path, next_depth, out)
        out.append("}")
        return
    raise JsonCodecError(
        f"{path}: value of type {type(value).__name__} is not valid protocol JSON"
    )


def encode_json(value: Any, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Strictly encode a Python JSON value to compact UTF-8 JSON text."""
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    out: list[str] = []
    _encode_value(value, max_depth, "$", 0, out)
    return "".join(out)


def parse_decimal_u64(text: str, field: str = "value") -> int:
    """Parse a canonical unsigned 64-bit decimal string (digits only, no leading zeros)."""
    if not isinstance(text, str):
        raise JsonCodecError(f"'{field}' must be a decimal u64 string")
    if not text or not all("0" <= ch <= "9" for ch in text):
        raise JsonCodecError(f"'{field}': {text!r} must be a decimal u64 string")
    if len(text) > 1 and text[0] == "0":
        raise JsonCodecError(f"'{field}': {text!r} must be a decimal u64 string")
    if len(text) > 20:
        raise JsonCodecError(f"'{field}': {text!r} must fit in 64 bits")
    value = int(text)
    if value > U64_MAX:
        raise JsonCodecError(f"'{field}': {text!r} must fit in 64 bits")
    return value


def format_decimal_u64(value: int, field: str = "value") -> str:
    """Format an unsigned 64-bit integer as a canonical decimal string."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise JsonCodecError(f"'{field}' must be an integer in 0..{U64_MAX}")
    if value < 0 or value > U64_MAX:
        raise JsonCodecError(f"'{field}' is out of u64 range: {value}")
    return str(value)


__all__ = [
    "DEFAULT_MAX_DEPTH",
    "JsonCodecError",
    "JsonDepthError",
    "JsonPrimitive",
    "JsonValue",
    "U64_MAX",
    "encode_json",
    "format_decimal_u64",
    "json_depth",
    "normalize_app_json",
    "parse_decimal_u64",
    "parse_json",
    "validate_json_value",
    "validate_raw_json",
]
