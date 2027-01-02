"""Tests for `tear_host.gen` (`GenDesc`, `Charset`, and `g.*`)."""

from __future__ import annotations

import math

import pytest

from tear_host import Charset, GenDesc, JsonCodecError, g


def test_descriptions_match_cross_language_shapes() -> None:
    assert g.const("Add").to_dict() == {"kind": "const", "value": "Add"}
    assert g.constant("Add") == g.const("Add")
    assert g.const(None).to_dict() == {"kind": "const", "value": None}
    assert g.const(True).to_dict() == {"kind": "const", "value": True}
    assert g.bool().to_dict() == {"kind": "bool"}
    assert g.boolean() == g.bool()
    assert g.int(1, 3).to_dict() == {"kind": "int", "min": 1, "max": 3}
    assert g.int(-5, -5).to_dict() == {"kind": "int", "min": -5, "max": -5}
    assert g.string().to_dict() == {"kind": "string", "charset": "unicode"}
    assert g.string(Charset.ASCII, min_len=2, max_len=8).to_dict() == {
        "kind": "string",
        "charset": "ascii",
        "minLen": 2,
        "maxLen": 8,
    }
    assert g.alphanumeric().min_len(1).max_len(6).to_dict() == {
        "kind": "string",
        "charset": "alphanumeric",
        "minLen": 1,
        "maxLen": 6,
    }
    assert g.ascii(min_len=0, max_len=4).to_dict() == {
        "kind": "string",
        "charset": "ascii",
        "minLen": 0,
        "maxLen": 4,
    }
    assert g.ascii_printable(max_len=10).to_dict() == {
        "kind": "string",
        "charset": "ascii_printable",
        "maxLen": 10,
    }
    assert g.element(["a", "b"]).to_dict() == {"kind": "element", "values": ["a", "b"]}
    assert g.one_of(g.bool(), g.const(1)).to_dict() == {
        "kind": "oneOf",
        "of": [{"kind": "bool"}, {"kind": "const", "value": 1}],
    }
    assert g.frequency((2, g.bool()), (5, g.int(0, 1))).to_dict() == {
        "kind": "frequency",
        "of": [
            {"weight": 2, "gen": {"kind": "bool"}},
            {"weight": 5, "gen": {"kind": "int", "min": 0, "max": 1}},
        ],
    }
    assert g.option(g.bool()).to_dict() == {
        "kind": "option",
        "of": {"kind": "bool"},
    }
    assert g.array(g.bool()).min_len(0).max_len(4).to_dict() == {
        "kind": "array",
        "of": {"kind": "bool"},
        "minLen": 0,
        "maxLen": 4,
    }
    assert g.array(g.int(1, 2), min_len=1, max_len=3).to_dict() == {
        "kind": "array",
        "of": {"kind": "int", "min": 1, "max": 2},
        "minLen": 1,
        "maxLen": 3,
    }
    assert g.tuple(g.bool(), g.int(0, 1)).to_dict() == {
        "kind": "tuple",
        "of": [{"kind": "bool"}, {"kind": "int", "min": 0, "max": 1}],
    }
    assert g.object({"n": g.int(1, 2), "op": g.const("Add")}).to_dict() == {
        "kind": "object",
        "fields": {
            "n": {"kind": "int", "min": 1, "max": 2},
            "op": {"kind": "const", "value": "Add"},
        },
    }


def test_object_preserves_order_and_emits_order_for_integer_keys_or_explicit_order() -> None:
    int_keys = g.object({"1": g.bool(), "0": g.const(True)})
    assert int_keys.to_dict() == {
        "kind": "object",
        "fields": {
            "1": {"kind": "bool"},
            "0": {"kind": "const", "value": True},
        },
        "order": ["1", "0"],
    }
    # Key insertion order is preserved in serialized JSON text too.
    assert int_keys.to_json() == (
        '{"kind":"object","fields":{"1":{"kind":"bool"},"0":{"kind":"const","value":true}},'
        '"order":["1","0"]}'
    )

    # Leading-zero keys like "01" are NOT integer-like, so "order" is omitted.
    non_int_keys = g.object({"01": g.bool(), "a": g.int(0, 1)})
    assert "order" not in non_int_keys.to_dict()

    # Explicit order overrides and always writes "order".
    explicit = g.object({"a": g.bool(), "b": g.int(1, 2)}, order=["b", "a"])
    assert explicit.to_dict()["order"] == ["b", "a"]


def test_const_and_element_normalize_negative_zero() -> None:
    c = g.const(-0.0)
    val = c.to_dict()["value"]
    assert isinstance(val, float)
    assert val == 0.0 and math.copysign(1.0, val) > 0.0
    assert c.to_json() == '{"kind":"const","value":0.0}'

    e = g.element([-0.0, {"x": -0.0}])
    assert e.to_json() == '{"kind":"element","values":[0.0,{"x":0.0}]}'


def test_chainable_min_len_and_max_len_do_not_mutate_original() -> None:
    base = g.string()
    bounded = base.min_len(2).max_len(5)
    assert base.to_dict() == {"kind": "string", "charset": "unicode"}
    assert bounded.to_dict() == {
        "kind": "string",
        "charset": "unicode",
        "minLen": 2,
        "maxLen": 5,
    }
    # Mutating the dict returned by .json/.to_dict does not mutate GenDesc.
    mutated = bounded.json
    mutated["minLen"] = 999
    assert bounded.to_dict()["minLen"] == 2


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="min 5 is past max 2"):
        g.int(5, 2)
    with pytest.raises(ValueError, match="integer"):
        g.int(True, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="64-bit"):
        g.int(0, 1 << 64)

    with pytest.raises(ValueError, match="unknown charset"):
        g.string("latin1")
    with pytest.raises(ValueError, match="min_len"):
        g.string(min_len=-1)
    with pytest.raises(ValueError, match="min_len 5 is past max_len 2"):
        g.string(min_len=5, max_len=2)
    with pytest.raises(ValueError, match="minLen applies to string and array"):
        g.int(0, 10).min_len(1)
    with pytest.raises(ValueError, match="maxLen applies to string and array"):
        g.bool().max_len(1)
    with pytest.raises(ValueError, match="minLen 4 is past maxLen 2"):
        g.array(g.bool()).max_len(2).min_len(4)

    with pytest.raises(ValueError, match="at least one value"):
        g.element([])
    with pytest.raises(TypeError, match="bare str"):
        g.element("abc")

    with pytest.raises(ValueError, match="at least one generator"):
        g.one_of()
    with pytest.raises(TypeError, match="GenDesc"):
        g.one_of("not-a-gen")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="at least one generator"):
        g.frequency()
    with pytest.raises(ValueError, match="weight"):
        g.frequency((0, g.bool()))
    with pytest.raises(ValueError, match="weight"):
        g.frequency((True, g.bool()))

    with pytest.raises(ValueError, match="at least one generator"):
        g.tuple()

    with pytest.raises(ValueError, match="at least one field"):
        g.object({})
    with pytest.raises(ValueError, match="__proto__"):
        g.object({"__proto__": g.bool()})
    with pytest.raises(ValueError, match="every field"):
        g.object({"a": g.bool(), "b": g.bool()}, order=["a"])
    with pytest.raises(ValueError, match="twice"):
        g.object({"a": g.bool(), "b": g.bool()}, order=["a", "a"])
    with pytest.raises(ValueError, match="every field"):
        g.object({"a": g.bool()}, order=["x"])
    with pytest.raises(TypeError, match="sequence"):
        g.object({"a": g.bool()}, order="a")

    with pytest.raises(JsonCodecError):
        g.const(float("nan"))
    with pytest.raises(JsonCodecError):
        g.const(float("inf"))
    with pytest.raises(JsonCodecError):
        g.const({"__proto__": 1})
    with pytest.raises(ValueError, match="kind"):
        GenDesc({"not_kind": 1})
