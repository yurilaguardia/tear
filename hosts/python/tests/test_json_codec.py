"""Tests for strict protocol v4 JSON parsing, validation, normalization, and encoding."""

from __future__ import annotations

import math

import pytest

from tear_host.json_codec import (
    U64_MAX,
    JsonCodecError,
    JsonDepthError,
    encode_json,
    format_decimal_u64,
    json_depth,
    normalize_app_json,
    parse_decimal_u64,
    parse_json,
    validate_json_value,
    validate_raw_json,
)


def test_parse_valid_scalars_and_structures() -> None:
    assert parse_json("null") is None
    assert parse_json("true") is True
    assert parse_json("false") is False
    assert parse_json("0") == 0
    assert type(parse_json("0")) is int
    assert parse_json("0.0") == 0.0
    assert type(parse_json("0.0")) is float
    assert parse_json("0.00000000000000000000") == 0.0
    assert parse_json("0e0") == 0.0
    assert parse_json("0e999999") == 0.0
    assert parse_json("42") == 42
    assert parse_json("-42") == -42
    assert parse_json("1.5") == 1.5
    assert parse_json("-3.141592653589793") == -3.141592653589793
    assert parse_json("1e10") == 1e10
    assert parse_json("1e-400") == 0.0
    assert parse_json("1e308") == 1e308
    assert parse_json("-1e308") == -1e308
    assert parse_json("9223372036854775807") == 9223372036854775807
    assert parse_json("-9223372036854775808") == -9223372036854775808
    assert parse_json("18446744073709551615") == 18446744073709551615
    assert parse_json("18446744073709551616") == 18446744073709551616
    assert parse_json(r'"hello"') == "hello"
    assert (
        parse_json(r'"escaped \" \\ \/ \b \f \n \r \t \u0000 \u0041 \uD83D\uDE00"')
        == 'escaped " \\ / \b \f \n \r \t \x00 A \U0001f600'
    )
    assert parse_json('"unicode \U0001f600 caf\u00e9 \u65e5\u672c\u8a9e"') == (
        "unicode \U0001f600 caf\u00e9 \u65e5\u672c\u8a9e"
    )
    assert parse_json("{}") == {}
    assert parse_json("[]") == []
    assert parse_json('{"a":1,"b":[true,false,null,{"c":"x","d":1.25}]}') == {
        "a": 1,
        "b": [True, False, None, {"c": "x", "d": 1.25}],
    }
    assert parse_json(r'{"k\u0031":1,"k2":2}') == {"k1": 1, "k2": 2}
    assert parse_json(b' \t\r\n {"ok": true} \r\n ') == {"ok": True}


def test_parse_preserves_key_insertion_order() -> None:
    obj = parse_json('{"z":1,"a":2,"m":3}')
    assert isinstance(obj, dict)
    assert list(obj.keys()) == ["z", "a", "m"]
    assert encode_json(obj) == '{"z":1,"a":2,"m":3}'


@pytest.mark.parametrize(
    "text",
    [
        "-0",
        "-0.0",
        "-0.000",
        "-0e0",
        "-0e10",
        "-0.0e-5",
        "-1e-400",
        "-0." + "0" * 330 + "1",
        '{"a":[{"b":-0}]}',
        '{"a":[{"b":-0.0}]}',
    ],
)
def test_rejects_negative_zero_variants(text: str) -> None:
    with pytest.raises(JsonCodecError, match="negative zero"):
        parse_json(text)
    with pytest.raises(JsonCodecError, match="negative zero"):
        validate_raw_json(text)


@pytest.mark.parametrize(
    "text",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "undefined",
        "1e309",
        "-1e309",
        "1e999",
        "1e400",
        "1" + "0" * 310,
    ],
)
def test_rejects_non_finite_and_overflow_numbers(text: str) -> None:
    with pytest.raises(JsonCodecError):
        parse_json(text)
    with pytest.raises(JsonCodecError):
        validate_raw_json(text)


@pytest.mark.parametrize(
    "text",
    [
        "01",
        "-01",
        "00",
        ".5",
        "-.5",
        "5.",
        "5.e1",
        "+1",
        "1e",
        "1e+",
        "1e-",
        "-",
        "[1,]",
        '{"a":1,}',
        "// comment\n1",
        "/* comment */ 1",
        "1 2",
        '{"a":1} trailing',
        "",
        "   ",
        "\x0b1",
        "\x0c1",
        "\u00a01",
        "{'a':1}",
        '{a:1}',
        '"unterminated',
        '"bad\\x20escape"',
        '"raw\nnewline"',
        '"raw\ttab"',
        '"raw\x00nul"',
        '"raw\x1fctrl"',
        r'"\u123"',
        r'"\u123g"',
        r'"\uD800"',
        r'"\uDBFF"',
        r'"\uDC00"',
        r'"\uDFFF"',
        r'"\uD800a"',
        r'"\uD800\u0041"',
        r'"\uD83D\uD83D"',
        '"\ud800"',
        '"\udfff"',
    ],
)
def test_rejects_malformed_json_syntax(text: str) -> None:
    with pytest.raises(JsonCodecError):
        parse_json(text)


def test_rejects_invalid_utf8_bytes() -> None:
    with pytest.raises(JsonCodecError, match="UTF-8"):
        parse_json(b'{"a":"\xff"}')


def test_rejects_duplicate_object_keys_including_escaped_and_wide() -> None:
    wide_ok = "{" + ",".join(f'"k{i}":{i}' for i in range(48)) + "}"
    assert len(parse_json(wide_ok)) == 48  # type: ignore[arg-type]

    wide_dup = wide_ok[:-1] + ',"k7":999}'
    wide_escaped_dup = wide_ok[:-1] + r',"\u006b15":999}'

    cases = [
        ('{"a":1,"a":2}', "$.a: duplicate JSON object key"),
        (r'{"a":1,"\u0061":2}', "$.a: duplicate JSON object key"),
        (r'{"\u0061":1,"a":2}', "$.a: duplicate JSON object key"),
        (r'{"\uD83D\uDE00":1,"😀":2}', "$.😀: duplicate JSON object key"),
        ('{"outer":[{"x":1,"y":2,"x":3}]}', "$.outer[0].x: duplicate JSON object key"),
        (wide_dup, "$.k7: duplicate JSON object key"),
        (wide_escaped_dup, "$.k15: duplicate JSON object key"),
    ]
    for text, expected in cases:
        with pytest.raises(JsonCodecError) as exc_info:
            parse_json(text)
        assert expected in str(exc_info.value), (text, str(exc_info.value))


def test_rejects_proto_keys_plain_escaped_and_nested() -> None:
    cases = [
        ('{"__proto__":1}', "$.__proto__: '__proto__' key is forbidden in protocol values"),
        (r'{"\u005f_proto__":1}', "$.__proto__: '__proto__' key is forbidden in protocol values"),
        (
            '{"nested":[{"headers":{"__proto__":"x"}}]}',
            "$.nested[0].headers.__proto__: '__proto__' key is forbidden in protocol values",
        ),
    ]
    for text, expected in cases:
        with pytest.raises(JsonCodecError) as exc_info:
            parse_json(text)
        assert expected in str(exc_info.value)


def test_depth_limits_and_json_depth() -> None:
    assert json_depth(b'{"a":"[[[[","b":[{}]}') == 3
    assert json_depth(b'{"a":[[[[1]]]]}') == 5

    ok_64 = "[" * 64 + "1" + "]" * 64
    err_65 = "[" * 65 + "1" + "]" * 65
    parse_json(ok_64, max_depth=64)
    with pytest.raises(JsonDepthError):
        parse_json(err_65, max_depth=64)

    deep_127 = "[" * 127 + "1" + "]" * 127
    deep_128 = "[" * 128 + "1" + "]" * 128
    parse_json(deep_127, max_depth=127)
    with pytest.raises(JsonDepthError):
        parse_json(deep_128, max_depth=127)

    nested: object = 1
    for _ in range(65):
        nested = [nested]
    with pytest.raises(JsonDepthError):
        encode_json(nested, max_depth=64)


def test_encode_json_formatting_and_strictness() -> None:
    # Compact, insertion-ordered, raw UTF-8, slash not escaped, control chars escaped.
    assert encode_json(None) == "null"
    assert encode_json(True) == "true"
    assert encode_json(False) == "false"
    assert encode_json(0) == "0"
    assert encode_json(1) == "1"
    assert encode_json(0.0) == "0.0"
    assert encode_json(1.5) == "1.5"
    assert encode_json("a/b") == '"a/b"'
    assert encode_json('"\n\r\t\b\f\\\x00\x1f') == r'"\"\n\r\t\b\f\\\u0000\u001f"'
    assert encode_json("hi \u2603 \U0001f600 caf\u00e9 \u65e5\u672c\u8a9e") == (
        '"hi \u2603 \U0001f600 caf\u00e9 \u65e5\u672c\u8a9e"'
    )
    assert encode_json({"b": [True, False, 1, 0, None], "a": {"x": "y"}}) == (
        '{"b":[true,false,1,0,null],"a":{"x":"y"}}'
    )

    # bool vs int distinction
    assert encode_json([True, False, 1, 0]) == "[true,false,1,0]"

    # Strict rejections on encode
    with pytest.raises(JsonCodecError, match="negative zero"):
        encode_json(-0.0)
    with pytest.raises(JsonCodecError, match="non-finite"):
        encode_json(float("nan"))
    with pytest.raises(JsonCodecError, match="non-finite"):
        encode_json(float("inf"))
    with pytest.raises(JsonCodecError, match="non-finite"):
        encode_json(float("-inf"))
    with pytest.raises(JsonCodecError, match="non-finite"):
        encode_json(10**310)
    with pytest.raises(JsonCodecError, match="__proto__"):
        encode_json({"__proto__": 1})
    with pytest.raises(JsonCodecError, match="surrogate"):
        encode_json("\ud800")
    with pytest.raises(JsonCodecError, match="string"):
        encode_json({1: "a"})  # type: ignore[dict-item]
    with pytest.raises(JsonCodecError):
        encode_json(object())


def test_validate_json_value_formats_nested_paths() -> None:
    with pytest.raises(JsonCodecError) as exc_info:
        validate_json_value({"a": [1, {"b": {"__proto__": True}}]})
    assert (
        str(exc_info.value)
        == "$.a[1].b.__proto__: '__proto__' key is forbidden in protocol values"
    )
    with pytest.raises(JsonCodecError) as exc_info:
        validate_json_value({"items": [{"val": -0.0}]})
    assert (
        str(exc_info.value)
        == "$.items[0].val: negative zero (-0) is not preserved across JSON"
    )


def test_normalize_app_json_converts_negative_zero_and_validates() -> None:
    normalized = normalize_app_json(
        {
            "neg_zero": -0.0,
            "nested": (-0.0, [True, False, 0, 1, -0.0]),
            "text": "hi \u2603",
        }
    )
    assert normalized == {
        "neg_zero": 0.0,
        "nested": [0.0, [True, False, 0, 1, 0.0]],
        "text": "hi \u2603",
    }
    assert isinstance(normalized, dict)
    assert math.copysign(1.0, normalized["neg_zero"]) > 0.0  # type: ignore[arg-type]
    assert encode_json(normalized) == '{"neg_zero":0.0,"nested":[0.0,[true,false,0,1,0.0]],"text":"hi \u2603"}'

    with pytest.raises(JsonCodecError, match="non-finite"):
        normalize_app_json({"x": float("nan")})
    with pytest.raises(JsonCodecError, match="__proto__"):
        normalize_app_json({"__proto__": 1})
    with pytest.raises(JsonCodecError, match="surrogate"):
        normalize_app_json("\udc00")


def test_decimal_u64_parse_and_format() -> None:
    assert parse_decimal_u64("0", "seed") == 0
    assert parse_decimal_u64("42", "seed") == 42
    assert parse_decimal_u64("18446744073709551615", "seed") == U64_MAX

    assert format_decimal_u64(0, "seed") == "0"
    assert format_decimal_u64(U64_MAX, "seed") == "18446744073709551615"

    for bad_text in [
        "",
        "00",
        "01",
        "-1",
        "+1",
        " 1",
        "1 ",
        "1.0",
        "18446744073709551616",
        "999999999999999999999",
        "abc",
        "\u0662",  # Arabic-Indic digit 2 (not ASCII)
    ]:
        with pytest.raises(JsonCodecError):
            parse_decimal_u64(bad_text, "nowNs")

    with pytest.raises(JsonCodecError):
        parse_decimal_u64(123, "nowNs")  # type: ignore[arg-type]

    for bad_val in [-1, U64_MAX + 1, True, False, 1.0, "1"]:
        with pytest.raises(JsonCodecError):
            format_decimal_u64(bad_val, "nowNs")  # type: ignore[arg-type]


def test_numeric_and_str_enum_subclasses_encode_and_normalize() -> None:
    from enum import Enum, IntEnum

    class Code(int, Enum):
        OK = 200

    class Status(IntEnum):
        CREATED = 201

    class Rate(float, Enum):
        FULL = 1.0
        NEG_ZERO = -0.0

    class Tag(str, Enum):
        ALPHA = "alpha"

    assert encode_json(Code.OK) == "200"
    assert encode_json(Status.CREATED) == "201"
    assert encode_json(Rate.FULL) == "1.0"
    assert encode_json(Tag.ALPHA) == '"alpha"'
    assert encode_json({Tag.ALPHA: [Code.OK, Rate.FULL]}) == '{"alpha":[200,1.0]}'

    norm = normalize_app_json(
        {
            Tag.ALPHA: [Code.OK, Status.CREATED, Rate.FULL, Rate.NEG_ZERO, Tag.ALPHA],
        }
    )
    assert isinstance(norm, dict)
    keys = list(norm.keys())
    assert keys == ["alpha"] and type(keys[0]) is str
    items = norm["alpha"]
    assert isinstance(items, list)
    assert items == [200, 201, 1.0, 0.0, "alpha"]
    assert type(items[0]) is int
    assert type(items[1]) is int
    assert type(items[2]) is float
    assert type(items[3]) is float and math.copysign(1.0, items[3]) > 0.0
    assert type(items[4]) is str
    assert encode_json(norm) == '{"alpha":[200,201,1.0,0.0,"alpha"]}'
