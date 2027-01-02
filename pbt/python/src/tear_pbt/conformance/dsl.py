from __future__ import annotations

import math
from typing import Any

from tear_pbt import gen
from tear_pbt.gen import (
    Gen,
    bits_to_float32,
    bits_to_float64,
    float32_to_bits,
    float64_to_bits,
)
from tear_pbt.source import ChoiceSource

_JS_MIN_SAFE = -(2**53 - 1)
_JS_MAX_SAFE = 2**53 - 1
_CANONICAL_NAN_BITS = 0x7FF8000000000000

_INT64_TOP_KINDS = frozenset(
    {
        "int64",
        "uint64",
        "int128",
        "uint128",
        "nonZeroI128",
        "nonZeroU128",
    }
)

_NONZERO_BUILDERS = {
    "nonZeroU8": gen.non_zero_u8,
    "nonZeroU16": gen.non_zero_u16,
    "nonZeroU32": gen.non_zero_u32,
    "nonZeroU64": gen.non_zero_u64,
    "nonZeroU128": gen.non_zero_u128,
    "nonZeroI8": gen.non_zero_i8,
    "nonZeroI16": gen.non_zero_i16,
    "nonZeroI32": gen.non_zero_i32,
    "nonZeroI64": gen.non_zero_i64,
    "nonZeroI128": gen.non_zero_i128,
}


def parse_dsl_float(raw: Any) -> float:
    if isinstance(raw, dict):
        if "$float" in raw:
            tag = str(raw["$float"])
            if tag == "-0.0":
                return -0.0
            if tag == "+Inf":
                return math.inf
            if tag == "-Inf":
                return -math.inf
            if tag == "NaN":
                return bits_to_float64(_CANONICAL_NAN_BITS)
            raise ValueError(f"Unknown $float tag: {tag}")
        if "$floatBits" in raw:
            return bits_to_float64(int(str(raw["$floatBits"]), 16))
    return float(raw)


def _round_float32(x: float) -> float:
    return bits_to_float32(float32_to_bits(x))


def encode_dsl_json_value(v: Any, top_gen_kind: str | None = None) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"$float": "NaN"}
        if math.isinf(v):
            return {"$float": "+Inf" if v > 0 else "-Inf"}
        if v == 0.0 and math.copysign(1.0, v) < 0:
            return {"$float": "-0.0"}
        return {
            "$floatBits": f"{float64_to_bits(v):016x}",
            "approx": v,
        }
    if isinstance(v, (bytes, bytearray)):
        return {"$bytes": bytes(v).hex()}
    if isinstance(v, int):
        if (
            top_gen_kind in _INT64_TOP_KINDS
            or v < _JS_MIN_SAFE
            or v > _JS_MAX_SAFE
        ):
            return {"$int": str(v)}
        return v
    if isinstance(v, (list, tuple)):
        return [encode_dsl_json_value(item) for item in v]
    if isinstance(v, dict):
        return {k: encode_dsl_json_value(val) for k, val in v.items()}
    return v


def _eval_simple_filter(val: Any, pred: dict[str, Any]) -> bool:
    op = str(pred["op"])
    if op == "modEq":
        m = int(pred["mod"])
        rem = int(pred["rem"])
        return (int(val) % m) == rem
    if op == "nonEmpty":
        if isinstance(val, (str, bytes, bytearray, list, tuple)):
            return len(val) > 0
        return False
    if op == "ne":
        return val != pred["value"]
    raise ValueError(f"Unknown filter predicate op: {op}")


def build_dsl_gen(spec: dict[str, Any]) -> Gen[Any]:
    kind = str(spec["kind"])
    if kind == "constant":
        return gen.constant(spec["value"])
    if kind == "bool":
        p = float(spec["p"]) if "p" in spec else 0.5
        return gen.bool(p)
    if kind in ("int", "int64"):
        lo = int(spec["min"])
        hi = int(spec["max"])
        orig = None if spec.get("origin") is None else int(spec["origin"])
        return gen.int(lo, hi, origin=orig)
    if kind == "uint64":
        lo = int(spec["min"])
        hi = int(spec["max"])
        orig = None if spec.get("origin") is None else int(spec["origin"])
        return gen.uint64(lo, hi, origin=orig)
    if kind == "int128":
        lo = int(spec["min"])
        hi = int(spec["max"])
        orig = None if spec.get("origin") is None else int(spec["origin"])
        return gen.int128(lo, hi, origin=orig)
    if kind == "uint128":
        lo = int(spec["min"])
        hi = int(spec["max"])
        orig = None if spec.get("origin") is None else int(spec["origin"])
        return gen.uint128(lo, hi, origin=orig)
    if kind in _NONZERO_BUILDERS:
        return _NONZERO_BUILDERS[kind]()
    if kind == "float32":
        kwargs: dict[str, Any] = {
            "allow_nan": bool(spec.get("allowNan", False)),
            "allow_infinity": bool(spec.get("allowInfinity", False)),
            "allow_neg_zero": bool(spec.get("allowNegZero", True)),
        }
        if "min" in spec:
            kwargs["min"] = _round_float32(parse_dsl_float(spec["min"]))
        if "max" in spec:
            kwargs["max"] = _round_float32(parse_dsl_float(spec["max"]))
        return gen.float32(**kwargs)
    if kind == "float64":
        kwargs = {
            "allow_nan": bool(spec.get("allowNan", False)),
            "allow_infinity": bool(spec.get("allowInfinity", False)),
            "allow_neg_zero": bool(spec.get("allowNegZero", True)),
        }
        if "min" in spec:
            kwargs["min"] = parse_dsl_float(spec["min"])
        if "max" in spec:
            kwargs["max"] = parse_dsl_float(spec["max"])
        return gen.float64(**kwargs)
    if kind == "bytes":
        min_len = int(spec.get("minLen", 0))
        max_len = int(spec.get("maxLen", 64))
        return gen.bytes(min_len=min_len, max_len=max_len)
    if kind == "string":
        min_len = int(spec.get("minLen", 0))
        max_len = int(spec.get("maxLen", 64))
        charset = str(spec.get("charset", "unicode"))
        return gen.string(min_len=min_len, max_len=max_len, charset=charset)
    if kind == "array":
        elem = build_dsl_gen(spec["elem"])
        min_len = int(spec.get("minLen", 0))
        max_len = int(spec.get("maxLen", 32))
        return gen.list(elem, min_len=min_len, max_len=max_len)
    if kind == "set":
        elem = build_dsl_gen(spec["elem"])
        min_len = int(spec.get("minLen", 0))
        max_len = int(spec.get("maxLen", 32))
        return gen.unique_list(elem, min_len=min_len, max_len=max_len)
    if kind == "tuple":
        items = [build_dsl_gen(item) for item in spec["items"]]
        return gen.tuple(*items)
    if kind == "record":
        fields = {f["name"]: build_dsl_gen(f["gen"]) for f in spec["fields"]}
        return gen.record(fields)
    if kind == "constantFrom":
        return gen.constant_from(*spec["values"])
    if kind == "oneOf":
        opts = [build_dsl_gen(o) for o in spec["options"]]
        return gen.one_of(*opts)
    if kind == "frequency":
        branches = [(int(wb["weight"]), build_dsl_gen(wb["gen"])) for wb in spec["options"]]
        return gen.frequency(*branches)
    if kind == "filter":
        inner = build_dsl_gen(spec["gen"])
        pred = spec["pred"]
        max_tries = int(spec.get("maxTries", 16))
        return inner.filter(lambda v: _eval_simple_filter(v, pred), max_tries)
    if kind == "label":
        return build_dsl_gen(spec["gen"]).label(str(spec["name"]))
    if kind == "withLabels":
        inner = build_dsl_gen(spec["gen"])

        def draw_with_labels(src: ChoiceSource) -> dict[str, Any]:
            mark = len(src.labels)
            value = inner.draw(src)
            return {"value": value, "labels": list(src.labels[mark:])}

        return Gen(draw_with_labels)
    if kind == "edges":
        return build_dsl_gen(spec["gen"]).edges(bool(spec["enabled"]))
    if kind == "flatMap":
        head = build_dsl_gen(spec["gen"])
        bind_kind = str(spec["bind"])
        if bind_kind == "repeatLen":
            elem_spec = spec["elem"]
            return head.flat_map(
                lambda head_val: build_dsl_gen(
                    {
                        "kind": "array",
                        "elem": elem_spec,
                        "minLen": int(head_val),
                        "maxLen": int(head_val),
                    }
                ).map(lambda items, n=int(head_val): {"n": n, "items": items})
            )
        if bind_kind == "rangeFromFirst":
            return head.flat_map(
                lambda head_val: build_dsl_gen(
                    {
                        "kind": "int",
                        "min": int(head_val),
                        "max": int(head_val) + 100,
                    }
                ).map(lambda hi, lo=int(head_val): [lo, hi])
            )
        raise ValueError(f"Unknown flatMap bind kind: {bind_kind}")
    if kind == "recursive":
        max_depth = int(spec.get("maxDepth", 5))
        base_gen = build_dsl_gen(spec["base"])

        def run_depth(depth: int) -> Gen[Any]:
            if depth >= max_depth:
                return base_gen
            sub = run_depth(depth + 1)
            branch_gen = Gen(lambda s: {"branch": [sub.draw(s), sub.draw(s)]})
            return gen.frequency((3, base_gen), (1, branch_gen))

        return run_depth(0)
    raise ValueError(f"Unknown generator kind: {kind}")


def eval_top_level_dsl_gen(src: ChoiceSource, spec: dict[str, Any]) -> Any:
    return build_dsl_gen(spec).draw_arg(src)
