"""Serializable generator descriptions (`GenDesc` and `g.*`) for tear host protocol v4.

A host never executes a generator itself; it returns a JSON description that tear's
engine draws from its choice tape so every generated action replays and shrinks
deterministically across languages.
"""

from __future__ import annotations

import builtins
import copy
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Any

from .json_codec import (
    JsonValue,
    encode_json,
    normalize_app_json,
    validate_json_value,
)
from .wire import MAX_U32

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


class Charset(str, Enum):
    """Supported string generator character sets."""

    UNICODE = "unicode"
    ALPHANUMERIC = "alphanumeric"
    ASCII = "ascii"
    ASCII_PRINTABLE = "ascii_printable"


_VALID_CHARSETS: frozenset[str] = frozenset(c.value for c in Charset)


def _check_non_neg_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer, got {value!r}")
    return int(value)


def _check_i64(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer, got {value!r}")
    if value < _I64_MIN or value > _I64_MAX:
        raise ValueError(f"{context} must fit in signed 64-bit integer range, got {value}")
    return int(value)


def _check_len_bounds(
    min_len: int | None, max_len: int | None, context: str
) -> tuple[int | None, int | None]:
    resolved_min = (
        _check_non_neg_int(min_len, f"{context}: min_len") if min_len is not None else None
    )
    resolved_max = (
        _check_non_neg_int(max_len, f"{context}: max_len") if max_len is not None else None
    )
    if resolved_min is not None and resolved_max is not None and resolved_min > resolved_max:
        raise ValueError(
            f"{context}: min_len {resolved_min} is past max_len {resolved_max}"
        )
    return resolved_min, resolved_max


def _is_int_key(key: str) -> bool:
    if key == "0":
        return True
    return bool(key) and "1" <= key[0] <= "9" and all("0" <= ch <= "9" for ch in key)


def _require_gen_desc(value: Any, context: str) -> GenDesc:
    if not isinstance(value, GenDesc):
        raise TypeError(f"{context}: expected GenDesc, got {type(value).__name__}")
    return value


class GenDesc:
    """An immutable generator description serialized to JSON for tear's engine."""

    __slots__ = ("_desc",)

    def __init__(self, desc: dict[str, JsonValue]) -> None:
        if not isinstance(desc, dict) or not isinstance(desc.get("kind"), str):
            raise ValueError("GenDesc requires a JSON object with a string 'kind'")
        validate_json_value(desc)
        self._desc: dict[str, JsonValue] = copy.deepcopy(desc)

    @property
    def json(self) -> dict[str, JsonValue]:
        """Return a copy of the generator description as a JSON dict."""
        return copy.deepcopy(self._desc)

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a copy of the generator description as a JSON dict."""
        return copy.deepcopy(self._desc)

    def to_json(self) -> str:
        """Encode the generator description as compact protocol JSON text."""
        return encode_json(self._desc)

    def min_len(self, length: int) -> GenDesc:
        """Return a copy of this string or array generator with a minimum length."""
        return self._with_len("minLen", length)

    def max_len(self, length: int) -> GenDesc:
        """Return a copy of this string or array generator with a maximum length."""
        return self._with_len("maxLen", length)

    def _with_len(self, key: str, length: int) -> GenDesc:
        kind = self._desc.get("kind")
        if kind not in ("string", "array"):
            raise ValueError(
                f"{key} applies to string and array generators, not {kind!r}"
            )
        checked = _check_non_neg_int(length, key)
        updated = copy.deepcopy(self._desc)
        updated[key] = checked
        existing_min = updated.get("minLen")
        existing_max = updated.get("maxLen")
        if (
            isinstance(existing_min, int)
            and not isinstance(existing_min, bool)
            and isinstance(existing_max, int)
            and not isinstance(existing_max, bool)
            and existing_min > existing_max
        ):
            raise ValueError(
                f"minLen {existing_min} is past maxLen {existing_max}"
            )
        return GenDesc(updated)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GenDesc):
            return NotImplemented
        return self.to_json() == other.to_json()

    def __repr__(self) -> str:
        return f"GenDesc({self._desc!r})"


class _GenNamespace:
    """Builders for `GenDesc`, matching Rust `tear_host::g` and TypeScript `g.*`."""

    UNICODE = Charset.UNICODE.value
    ALPHANUMERIC = Charset.ALPHANUMERIC.value
    ASCII = Charset.ASCII.value
    ASCII_PRINTABLE = Charset.ASCII_PRINTABLE.value

    @staticmethod
    def const(value: Any) -> GenDesc:
        """Always draw `value` (normalized to strict protocol JSON)."""
        normalized = normalize_app_json(value)
        return GenDesc({"kind": "const", "value": normalized})

    @staticmethod
    def constant(value: Any) -> GenDesc:
        """Alias for `g.const(value)`."""
        return _GenNamespace.const(value)

    @staticmethod
    def bool() -> GenDesc:
        """Draw `True` or `False`."""
        return GenDesc({"kind": "bool"})

    @staticmethod
    def boolean() -> GenDesc:
        """Alias for `g.bool()`."""
        return _GenNamespace.bool()

    @staticmethod
    def int(min_val: builtins.int, max_val: builtins.int) -> GenDesc:
        """Draw an integer in `[min_val, max_val]` inclusive."""
        lo = _check_i64(min_val, "g.int: min_val")
        hi = _check_i64(max_val, "g.int: max_val")
        if lo > hi:
            raise ValueError(f"g.int: min {lo} is past max {hi}")
        return GenDesc({"kind": "int", "min": lo, "max": hi})

    @staticmethod
    def string(
        charset: str | Charset = Charset.UNICODE,
        *,
        min_len: builtins.int | None = None,
        max_len: builtins.int | None = None,
    ) -> GenDesc:
        """Draw a string over `charset` with optional length bounds."""
        charset_name = charset.value if isinstance(charset, Charset) else charset
        if not isinstance(charset_name, str) or charset_name not in _VALID_CHARSETS:
            raise ValueError(f"g.string: unknown charset {charset!r}")
        lo, hi = _check_len_bounds(min_len, max_len, "g.string")
        desc: dict[str, JsonValue] = {"kind": "string", "charset": charset_name}
        if lo is not None:
            desc["minLen"] = lo
        if hi is not None:
            desc["maxLen"] = hi
        return GenDesc(desc)

    @staticmethod
    def alphanumeric(
        *, min_len: builtins.int | None = None, max_len: builtins.int | None = None
    ) -> GenDesc:
        """Draw an alphanumeric string."""
        return _GenNamespace.string(
            Charset.ALPHANUMERIC, min_len=min_len, max_len=max_len
        )

    @staticmethod
    def ascii(
        *, min_len: builtins.int | None = None, max_len: builtins.int | None = None
    ) -> GenDesc:
        """Draw an ASCII string."""
        return _GenNamespace.string(Charset.ASCII, min_len=min_len, max_len=max_len)

    @staticmethod
    def ascii_printable(
        *, min_len: builtins.int | None = None, max_len: builtins.int | None = None
    ) -> GenDesc:
        """Draw a printable ASCII string."""
        return _GenNamespace.string(
            Charset.ASCII_PRINTABLE, min_len=min_len, max_len=max_len
        )

    @staticmethod
    def element(values: Iterable[Any]) -> GenDesc:
        """Draw one of `values`."""
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError(
                "g.element expects an iterable of values, not a bare str or bytes"
            )
        normalized: list[JsonValue] = [normalize_app_json(v) for v in values]
        if not normalized:
            raise ValueError("g.element needs at least one value to draw from")
        return GenDesc({"kind": "element", "values": normalized})

    @staticmethod
    def one_of(*gens: GenDesc) -> GenDesc:
        """Draw evenly from one of the given generators."""
        if not gens:
            raise ValueError("g.one_of needs at least one generator to draw from")
        branches: list[JsonValue] = [
            _require_gen_desc(gen, "g.one_of").to_dict() for gen in gens
        ]
        return GenDesc({"kind": "oneOf", "of": branches})

    @staticmethod
    def frequency(*weighted: builtins.tuple[builtins.int, GenDesc]) -> GenDesc:
        """Draw from weighted `(weight, gen)` branches (each weight >= 1)."""
        if not weighted:
            raise ValueError("g.frequency needs at least one generator to draw from")
        branches: list[JsonValue] = []
        for item in weighted:
            if not isinstance(item, builtins.tuple) or len(item) != 2:
                raise TypeError(
                    "g.frequency expects (weight, GenDesc) pairs"
                )
            weight, gen = item
            if (
                isinstance(weight, builtins.bool)
                or not isinstance(weight, builtins.int)
                or weight < 1
                or weight > MAX_U32
            ):
                raise ValueError(
                    f"g.frequency: each weight must be an integer in 1..{MAX_U32}, got {weight!r}"
                )
            checked_gen = _require_gen_desc(gen, "g.frequency")
            branches.append(
                {"weight": builtins.int(weight), "gen": checked_gen.to_dict()}
            )
        return GenDesc({"kind": "frequency", "of": branches})

    @staticmethod
    def option(gen: GenDesc) -> GenDesc:
        """Draw `None` or a value from `gen`."""
        checked = _require_gen_desc(gen, "g.option")
        return GenDesc({"kind": "option", "of": checked.to_dict()})

    @staticmethod
    def array(
        gen: GenDesc,
        *,
        min_len: builtins.int | None = None,
        max_len: builtins.int | None = None,
    ) -> GenDesc:
        """Draw a JSON array of elements drawn from `gen`."""
        checked = _require_gen_desc(gen, "g.array")
        lo, hi = _check_len_bounds(min_len, max_len, "g.array")
        desc: dict[str, JsonValue] = {"kind": "array", "of": checked.to_dict()}
        if lo is not None:
            desc["minLen"] = lo
        if hi is not None:
            desc["maxLen"] = hi
        return GenDesc(desc)

    @staticmethod
    def tuple(*gens: GenDesc) -> GenDesc:
        """Draw a fixed-length JSON array with one element per generator."""
        if not gens:
            raise ValueError("g.tuple needs at least one generator to draw from")
        parts: list[JsonValue] = [
            _require_gen_desc(gen, "g.tuple").to_dict() for gen in gens
        ]
        return GenDesc({"kind": "tuple", "of": parts})

    @staticmethod
    def object(
        fields: Mapping[str, GenDesc],
        *,
        order: Sequence[str] | None = None,
    ) -> GenDesc:
        """Draw a JSON object field by field in insertion order (or explicit `order`)."""
        if not isinstance(fields, Mapping):
            raise TypeError(
                f"g.object expects a mapping of field names to GenDesc, got {type(fields).__name__}"
            )
        if not fields:
            raise ValueError("g.object needs at least one field to draw from")

        encoded_fields: dict[str, JsonValue] = {}
        keys: list[str] = []
        has_int_key = False
        for key, gen in fields.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"g.object: field name must be a str, got {type(key).__name__}"
                )
            if key == "__proto__":
                raise ValueError("g.object: '__proto__' field is forbidden")
            validate_json_value(key)
            checked_gen = _require_gen_desc(gen, f"g.object[{key!r}]")
            encoded_fields[key] = checked_gen.to_dict()
            keys.append(key)
            if _is_int_key(key):
                has_int_key = True

        resolved_order: list[JsonValue] | None = None
        if order is not None:
            if isinstance(order, (str, bytes, bytearray)):
                raise TypeError("g.object: 'order' must be a sequence of field names")
            order_list = list(order)
            for name in order_list:
                if not isinstance(name, str):
                    raise TypeError(
                        f"g.object: 'order' entries must be str, got {type(name).__name__}"
                    )
            if len(set(order_list)) != len(order_list):
                raise ValueError("g.object: 'order' names a field twice")
            if set(order_list) != set(keys):
                raise ValueError("g.object: 'order' must list every field in 'fields'")
            resolved_order = list(order_list)
        elif has_int_key:
            resolved_order = list(keys)

        desc: dict[str, JsonValue] = {"kind": "object", "fields": encoded_fields}
        if resolved_order is not None:
            desc["order"] = resolved_order
        return GenDesc(desc)


g = _GenNamespace()

__all__ = [
    "Charset",
    "GenDesc",
    "g",
]
