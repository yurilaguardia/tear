from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tear_pbt import gen
from tear_pbt._core import (
    MAX_TAPE_ATOMS,
    MAX_TAPE_SPANS,
    Atom,
    PlainTape,
    PrngStream,
    Span,
    SpanKind,
    TokenDecodeError,
)
from tear_pbt.gen import (
    DBL_MAX,
    FLT_MAX,
    I8_MAX,
    I8_MIN,
    I16_MAX,
    I16_MIN,
    I32_MAX,
    I32_MIN,
    I64_MAX,
    I64_MIN,
    I128_MAX,
    I128_MIN,
    MIN_NORMAL_F32,
    MIN_NORMAL_F64,
    MIN_SUBNORMAL_F32,
    MIN_SUBNORMAL_F64,
    U8_MAX,
    U16_MAX,
    U32_MAX,
    U64_MAX,
    U128_MAX,
    ExpBucket,
    ExpBuckets,
    Gen,
    codepoint_to_rank,
    draw_all_args,
    float32_to_bits,
    float64_to_bits,
    get_charset_def,
    rank_to_codepoint,
)
from tear_pbt.gen.floats import _FMT_F32, _FMT_F64, bits_to_float32, bits_to_float64
from tear_pbt.sample import SampleError, regenerate, sample
from tear_pbt.source import (
    ChoiceSource,
    DataTooLarge,
    DrawAborted,
    FilterRejected,
    ReplayMismatch,
    SpanError,
    replay_tape_mismatch,
    same_choices,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC_DIR = REPO_ROOT / "pbt" / "spec"
GEN_FIXTURES_PATH = SPEC_DIR / "fixtures" / "generators" / "core.json"
TOKEN_FIXTURES_PATH = SPEC_DIR / "fixtures" / "tokens" / "vectors.json"
CHAR_TABLE_PATH = SPEC_DIR / "data" / "char_table.json"

JS_SAFE_INT_MIN = -((1 << 53) - 1)
JS_SAFE_INT_MAX = (1 << 53) - 1

WIDE_INT_KINDS = frozenset({"int64", "uint64", "int128", "uint128", "nonZeroI128", "nonZeroU128"})


def _parse_dsl_float_bound(val: Any) -> float:
    if isinstance(val, dict) and "$float" in val:
        tag = val["$float"]
        if tag == "-0.0":
            return -0.0
        if tag == "+Inf":
            return math.inf
        if tag == "-Inf":
            return -math.inf
        if tag == "NaN":
            return math.nan
        raise ValueError(f"Unknown $float tag: {tag!r}")
    return float(val)


def _build_dsl_gen(spec: dict[str, Any]) -> Gen[Any]:
    kind = spec["kind"]
    if kind == "constant":
        return gen.constant(spec["value"])
    if kind == "constantFrom":
        return gen.constant_from(*spec["values"])
    if kind == "bool":
        return gen.bool(spec.get("p", 0.5))
    if kind == "int":
        origin = spec.get("origin")
        return gen.int(
            int(spec["min"]),
            int(spec["max"]),
            origin=int(origin) if origin is not None else None,
        )
    if kind == "int64":
        origin = spec.get("origin")
        return gen.int64(
            int(spec["min"]),
            int(spec["max"]),
            origin=int(origin) if origin is not None else None,
        )
    if kind == "uint64":
        origin = spec.get("origin")
        return gen.uint64(
            int(spec["min"]),
            int(spec["max"]),
            origin=int(origin) if origin is not None else None,
        )
    if kind == "int128":
        origin = spec.get("origin")
        return gen.int128(
            int(spec["min"]),
            int(spec["max"]),
            origin=int(origin) if origin is not None else None,
        )
    if kind == "uint128":
        origin = spec.get("origin")
        return gen.uint128(
            int(spec["min"]),
            int(spec["max"]),
            origin=int(origin) if origin is not None else None,
        )
    if kind == "nonZeroU8":
        return gen.non_zero_u8()
    if kind == "nonZeroU16":
        return gen.non_zero_u16()
    if kind == "nonZeroU32":
        return gen.non_zero_u32()
    if kind == "nonZeroU64":
        return gen.non_zero_u64()
    if kind == "nonZeroU128":
        return gen.non_zero_u128()
    if kind == "nonZeroI8":
        return gen.non_zero_i8()
    if kind == "nonZeroI16":
        return gen.non_zero_i16()
    if kind == "nonZeroI32":
        return gen.non_zero_i32()
    if kind == "nonZeroI64":
        return gen.non_zero_i64()
    if kind == "nonZeroI128":
        return gen.non_zero_i128()
    if kind == "float64":
        return gen.float64(
            _parse_dsl_float_bound(spec["min"]) if "min" in spec else -DBL_MAX,
            _parse_dsl_float_bound(spec["max"]) if "max" in spec else DBL_MAX,
            allow_nan=spec.get("allowNan", False),
            allow_infinity=spec.get("allowInfinity", False),
            allow_neg_zero=spec.get("allowNegZero", True),
        )
    if kind == "float32":
        return gen.float32(
            _parse_dsl_float_bound(spec["min"]) if "min" in spec else -FLT_MAX,
            _parse_dsl_float_bound(spec["max"]) if "max" in spec else FLT_MAX,
            allow_nan=spec.get("allowNan", False),
            allow_infinity=spec.get("allowInfinity", False),
            allow_neg_zero=spec.get("allowNegZero", True),
        )
    if kind == "bytes":
        return gen.bytes(spec.get("minLen", 0), spec.get("maxLen", 64))
    if kind == "string":
        return gen.string(
            spec.get("minLen", 0),
            spec.get("maxLen", 64),
            charset=spec.get("charset", "unicode"),
        )
    if kind == "array":
        return gen.list(_build_dsl_gen(spec["elem"]), spec.get("minLen", 0), spec.get("maxLen", 32))
    if kind == "set":
        elem_gen = _build_dsl_gen(spec["elem"])
        lo = spec.get("minLen", 0)
        hi = spec.get("maxLen", 32)
        return gen.unique_list(elem_gen, lo, hi)
    if kind == "tuple":
        return gen.tuple([_build_dsl_gen(it) for it in spec["items"]])
    if kind == "record":
        fields = [(f["name"], _build_dsl_gen(f["gen"])) for f in spec["fields"]]
        return gen.record(fields)
    if kind == "oneOf":
        return gen.one_of([_build_dsl_gen(opt) for opt in spec["options"]])
    if kind == "frequency":
        branches = [(int(opt["weight"]), _build_dsl_gen(opt["gen"])) for opt in spec["options"]]
        return gen.frequency(branches)
    if kind == "edges":
        return gen.edges(_build_dsl_gen(spec["gen"]), bool(spec["enabled"]))
    if kind == "label":
        return gen.label(spec["name"], _build_dsl_gen(spec["gen"]))
    if kind == "withLabels":
        inner = _build_dsl_gen(spec["gen"])

        def _draw_with_labels(src: ChoiceSource) -> dict[str, Any]:
            mark = len(src.labels)
            val = inner.draw(src)
            return {"value": val, "labels": list(src.labels[mark:])}

        return Gen(_draw_with_labels)
    if kind == "filter":
        inner = _build_dsl_gen(spec["gen"])
        pred_spec = spec["pred"]
        op = pred_spec["op"]
        if op == "modEq":
            mod = int(pred_spec["mod"])
            rem = int(pred_spec["rem"])
            pred = lambda v: (v % mod) == rem
        elif op == "nonEmpty":
            pred = lambda v: len(v) > 0
        elif op == "ne":
            target = pred_spec["value"]
            pred = lambda v: v != target
        else:
            raise ValueError(f"Unknown filter pred op: {op!r}")
        return inner.filter(pred, spec.get("maxTries", 16))
    if kind == "flatMap":
        head = _build_dsl_gen(spec["gen"])
        bind = spec["bind"]
        if bind == "repeatLen":
            elem = _build_dsl_gen(spec["elem"])
            return head.flat_map(lambda n: gen.list(elem, n, n).map(lambda items: {"n": n, "items": items}))
        if bind == "rangeFromFirst":
            return head.flat_map(lambda lo: gen.int(lo, lo + 100).map(lambda hi: [lo, hi]))
        raise ValueError(f"Unknown flatMap bind: {bind!r}")
    if kind == "recursive":
        base = _build_dsl_gen(spec["base"])
        max_depth = spec.get("maxDepth", 5)
        return gen.recursive(
            base,
            lambda self_gen: Gen(lambda s: {"branch": [self_gen.draw(s), self_gen.draw(s)]}),
            max_depth,
        )
    raise ValueError(f"Unknown generator kind: {kind!r}")


def _encode_fixture_value(val: Any, root_wide_int: bool = False) -> Any:
    if val is None or isinstance(val, bool) or isinstance(val, str):
        return val
    if isinstance(val, int):
        if root_wide_int or val < JS_SAFE_INT_MIN or val > JS_SAFE_INT_MAX:
            return {"$int": str(val)}
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return {"$float": "NaN"}
        if math.isinf(val):
            return {"$float": "+Inf" if val > 0 else "-Inf"}
        if val == 0.0 and math.copysign(1.0, val) < 0:
            return {"$float": "-0.0"}
        bits = float64_to_bits(val)
        return {"$floatBits": f"{bits:016x}", "approx": val}
    if isinstance(val, bytes):
        return {"$bytes": val.hex()}
    if isinstance(val, (list, tuple)):
        return [_encode_fixture_value(x) for x in val]
    if isinstance(val, dict):
        return {k: _encode_fixture_value(v) for k, v in val.items()}
    raise TypeError(f"Cannot encode fixture value of type {type(val).__name__}")


def _values_equal(got: Any, expected: Any) -> bool:
    if isinstance(got, dict) and isinstance(expected, dict):
        if "$floatBits" in expected:
            return "$floatBits" in got and got["$floatBits"] == expected["$floatBits"]
        if got.keys() != expected.keys():
            return False
        return all(_values_equal(got[k], expected[k]) for k in expected)
    if isinstance(got, list) and isinstance(expected, list):
        return len(got) == len(expected) and all(_values_equal(a, b) for a, b in zip(got, expected, strict=True))
    return type(got) is type(expected) and got == expected


def test_all_780_generator_fixtures_match_spec() -> None:
    data = json.loads(GEN_FIXTURES_PATH.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    assert len(cases) >= 780

    for case in cases:
        cid = case["id"]
        spec = case["generator"]
        g = _build_dsl_gen(spec)
        if case["mode"] == "seed":
            seed = int(case["seed"])
            bias_enabled = bool(case.get("bias", True))
            src = ChoiceSource.for_exploration(seed, bias_enabled=bias_enabled)
        elif case["mode"] == "tape":
            tape = PlainTape.from_json(case["inputTape"])
            src = ChoiceSource.for_replay(tape)
        else:
            raise AssertionError(f"Unknown case mode {case['mode']!r} in {cid}")

        try:
            val = g.draw_arg(src)
            status = "ok"
        except FilterRejected:
            val = None
            status = "rejected"

        if case.get("expectedStatus") == "rejected":
            assert status == "rejected", f"{cid}: expected rejected, got {val!r}"
            continue

        assert status == "ok", f"{cid}: unexpectedly rejected"
        encoded = _encode_fixture_value(val, root_wide_int=spec["kind"] in WIDE_INT_KINDS)
        expected_val = case["expectedValue"]
        assert _values_equal(encoded, expected_val), (
            f"{cid}: value mismatch\n  got:      {encoded!r}\n  expected: {expected_val!r}"
        )
        got_tape = src.finish().to_json()
        expected_tape = case["expectedTape"]
        assert got_tape == expected_tape, (
            f"{cid}: tape mismatch\n  got:      {got_tape!r}\n  expected: {expected_tape!r}"
        )


def test_token_sample_fixtures_match_spec() -> None:
    data = json.loads(TOKEN_FIXTURES_PATH.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    sample_cases = [c for c in cases if c.get("mode") == "sample"]
    assert len(sample_cases) >= 6

    for case in sample_cases:
        cid = case["id"]
        sc = case["sample"]
        g = _build_dsl_gen(sc["generator"])
        items = sample(g, int(sc["seed"]), int(sc["count"]))
        assert len(items) == int(sc["count"]), cid
        picked = items[int(sc["index"])]
        regen = regenerate(g, picked.token)
        assert regen == picked.value, f"{cid}: regenerate mismatch"
        assert picked.token == case["token"], (
            f"{cid}: token mismatch\n  got:      {picked.token}\n  expected: {case['token']}"
        )


def test_char_table_matches_spec_json() -> None:
    spec_data = json.loads(CHAR_TABLE_PATH.read_text(encoding="utf-8"))
    assert spec_data["smallest_char"] == "a"
    assert spec_data["smallest_codepoint"] == 97
    for charset_name, cspec in spec_data["charsets"].items():
        defn = get_charset_def(charset_name)  # type: ignore[arg-type]
        assert defn.total == cspec["total"], charset_name
        assert len(defn.segments) == len(cspec["segments"]), charset_name
        for got_seg, exp_seg in zip(defn.segments, cspec["segments"], strict=True):
            assert got_seg.label == exp_seg["label"]
            assert got_seg.start == exp_seg["start"]
            assert got_seg.end == exp_seg["end"]
            assert got_seg.rank_offset == exp_seg["rank_offset"]
            assert got_seg.count == exp_seg["count"]
        assert rank_to_codepoint(charset_name, 0) == 97  # type: ignore[arg-type]
        assert codepoint_to_rank(charset_name, 97) == 0  # type: ignore[arg-type]
        for r in defn.edge_ranks:
            cp = rank_to_codepoint(charset_name, r)  # type: ignore[arg-type]
            assert codepoint_to_rank(charset_name, cp) == r  # type: ignore[arg-type]
    assert get_charset_def("alphanumeric").edge_ranks == ()
    assert len(get_charset_def("unicode").edge_ranks) == 20


def test_choice_source_prng_and_replay_rules() -> None:
    src = ChoiceSource.for_exploration(0)
    assert src.is_exploring
    assert src.bias_enabled
    assert src.rng is not None

    state0 = src.rng.state
    assert src.draw_atom(1, 0) == 0
    assert src.rng.state == state0
    assert src.chance(0.0) is False
    assert src.chance(1.0) is True
    assert src.rng.state == state0

    v_full = src.draw_atom(0, 0)
    assert 0 <= v_full <= U64_MAX
    assert src.atom_count == 2

    tape = src.finish()
    assert len(tape.atoms) == 2

    rep = ChoiceSource.for_replay(tape)
    assert not rep.is_exploring
    assert not rep.bias_enabled
    rep.bias_enabled = True
    assert not rep.bias_enabled
    assert rep.draw_atom(1, 0) == 0
    assert rep.draw_atom(0, 0) == v_full
    assert rep.draw_atom(10, 7) == 7

    rep_clamp = ChoiceSource.for_replay(PlainTape(atoms=[Atom(5, 6, 4)], spans=[]))
    clamped = rep_clamp.draw_atom(3, 1)
    assert clamped == 2

    rep_fb = ChoiceSource.for_replay(PlainTape(), fallback=42)
    fb_val = rep_fb.draw_atom(100, 0)
    assert fb_val == PrngStream(42).below(100)


def test_choice_source_strict_user_replay_checks_d33() -> None:
    tape = PlainTape(atoms=[Atom(3, 10, 0), Atom(1, 2, 0)], spans=[])

    ok_src = ChoiceSource.for_replay(tape, strict=True)
    assert ok_src.draw_atom(10, 0) == 3
    assert ok_src.draw_atom(2, 0) == 1
    ok_src.finish()

    width_bad = ChoiceSource.for_replay(tape, strict=True)
    with pytest.raises(ReplayMismatch, match="choice 0 is 10 wide"):
        width_bad.draw_atom(20, 0)

    toward_bad = ChoiceSource.for_replay(tape, strict=True)
    with pytest.raises(ReplayMismatch, match="shrinks toward 0"):
        toward_bad.draw_atom(10, 5)

    over_bad = ChoiceSource.for_replay(tape, strict=True)
    over_bad.draw_atom(10, 0)
    over_bad.draw_atom(2, 0)
    with pytest.raises(ReplayMismatch, match="ends after 2 choice"):
        over_bad.draw_atom(5, 0)

    under_bad = ChoiceSource.for_replay(tape, strict=True)
    under_bad.draw_atom(10, 0)
    with pytest.raises(ReplayMismatch, match="drew 1 of the token's 2 choice"):
        under_bad.finish()

    assert replay_tape_mismatch(tape.words(), ok_src.words()) is None
    assert replay_tape_mismatch(tape.words(), under_bad.words()) is not None


def test_choice_source_caps_and_span_errors_d34() -> None:
    src = ChoiceSource.for_exploration(1, max_atoms=2)
    src.draw_atom(10, 0)
    src.draw_atom(10, 0)
    with pytest.raises(DataTooLarge):
        src.draw_atom(10, 0)

    src_rec = ChoiceSource.for_exploration(1, max_atoms=1)
    src_rec.record_explored_atom(0, 2, 0)
    with pytest.raises(DataTooLarge):
        src_rec.record_explored_atom(0, 2, 0)

    src_sp = ChoiceSource.for_exploration(1, max_spans=2)
    s0 = src_sp.begin_span(SpanKind.ARG)
    s1 = src_sp.begin_span(SpanKind.CUSTOM)
    with pytest.raises(DataTooLarge):
        src_sp.begin_span(SpanKind.ALT)
    src_sp.end_span(s1)
    src_sp.end_span(s0)

    big_tuples = gen.list(gen.tuple(gen.constant(1)), min_len=40_000, max_len=40_000)
    big_src = ChoiceSource.for_exploration(7)
    with pytest.raises(DataTooLarge) as exc_info:
        big_tuples.draw_arg(big_src)
    assert isinstance(exc_info.value, DrawAborted)
    assert exc_info.value.kind == "data_too_large"
    assert big_src.span_count == MAX_TAPE_SPANS

    with pytest.raises(SampleError, match="tape atom or span limit"):
        sample(big_tuples, 7, 1)

    bad_sp = ChoiceSource.for_exploration(1)
    with pytest.raises(SpanError):
        bad_sp.end_span(0)
    h0 = bad_sp.begin_span(SpanKind.ARG)
    h1 = bad_sp.begin_span(SpanKind.CUSTOM)
    with pytest.raises(SpanError):
        bad_sp.end_span(h0)
    with pytest.raises(SpanError):
        bad_sp.finish()
    bad_sp.end_span(h1)
    bad_sp.end_span(h0)
    with pytest.raises(SpanError):
        bad_sp.insert_open_span_at(99, SpanKind.ELEM, 0)


def test_edges_and_labels_scoping_d24_d25() -> None:
    inner = gen.int(0, 1_000_000)
    for seed in range(20):
        s_off = ChoiceSource.for_exploration(seed, bias_enabled=True)
        v_off = gen.edges(inner, False).draw(s_off)
        s_unbiased = ChoiceSource.for_exploration(seed, bias_enabled=False)
        v_unbiased = inner.draw(s_unbiased)
        assert v_off == v_unbiased
        assert s_off.finish() == s_unbiased.finish()
        assert s_off.bias_enabled is True

    for seed in range(20):
        s_nested = ChoiceSource.for_exploration(seed, bias_enabled=True)
        v_nested = gen.edges(gen.edges(inner, True), False).draw(s_nested)
        s_biased = ChoiceSource.for_exploration(seed, bias_enabled=True)
        v_biased = inner.draw(s_biased)
        assert v_nested == v_biased
        assert s_nested.finish() == s_biased.finish()

    def _boom(_src: ChoiceSource) -> int:
        raise RuntimeError("boom")

    s_err = ChoiceSource.for_exploration(1, bias_enabled=True)
    with pytest.raises(RuntimeError, match="boom"):
        gen.edges(Gen(_boom), False).draw(s_err)
    assert s_err.bias_enabled is True

    s_lbl_err = ChoiceSource.for_exploration(1)
    with pytest.raises(RuntimeError, match="boom"):
        gen.label("should-not-record", Gen(_boom)).draw(s_lbl_err)
    assert s_lbl_err.labels == []

    even_labeled = gen.one_of(
        gen.label("odd", gen.constant(1)),
        gen.label("even", gen.constant(2)),
    ).filter(lambda x: x % 2 == 0, max_tries=32)
    for seed in range(30):
        src = ChoiceSource.for_exploration(seed)
        try:
            v = even_labeled.draw(src)
        except FilterRejected:
            continue
        assert v == 2
        assert src.labels == ["even"]

    dup_set = gen.set(
        gen.one_of(gen.label("a", gen.constant(1)), gen.label("b", gen.constant(2))),
        min_len=0,
        max_len=4,
    )
    for seed in range(30):
        src = ChoiceSource.for_exploration(seed)
        val = dup_set.draw(src)
        assert len(src.labels) == len(val)


def test_nonzero_generators_cover_both_signs_and_never_zero_d32() -> None:
    unsigned_gens = [
        (gen.non_zero_u8(), U8_MAX),
        (gen.non_zero_u16(), U16_MAX),
        (gen.non_zero_u32(), U32_MAX),
        (gen.non_zero_u64(), U64_MAX),
        (gen.non_zero_u128(), U128_MAX),
    ]
    for g, hi in unsigned_gens:
        for seed in range(40):
            v = g.draw(ChoiceSource.for_exploration(seed))
            assert 1 <= v <= hi

    signed_gens = [
        (gen.non_zero_i8(), I8_MIN, I8_MAX),
        (gen.non_zero_i16(), I16_MIN, I16_MAX),
        (gen.non_zero_i32(), I32_MIN, I32_MAX),
        (gen.non_zero_i64(), I64_MIN, I64_MAX),
        (gen.non_zero_i128(), I128_MIN, I128_MAX),
    ]
    for g, lo, hi in signed_gens:
        saw_pos = False
        saw_neg = False
        for seed in range(60):
            v = g.draw(ChoiceSource.for_exploration(seed))
            assert lo <= v <= hi
            assert v != 0
            if v > 0:
                saw_pos = True
            else:
                saw_neg = True
        assert saw_pos and saw_neg


def test_float_exp_buckets_and_subnormal_and_bounds() -> None:
    def _brute_buckets(fmt: Any, mag_lo: float, mag_hi: float) -> list[ExpBucket]:
        bits_lo = fmt.to_bits(0.0 if mag_lo == 0.0 else mag_lo)
        bits_hi = fmt.to_bits(0.0 if mag_hi == 0.0 else mag_hi)
        out: list[ExpBucket] = []
        if bits_lo == 0:
            out.append(ExpBucket(True, 0, 0, 0))
        if bits_hi > 0:
            pos_lo = max(bits_lo, 1)
            e_min = pos_lo >> fmt.mant_bits
            exps = list(range(max(1, e_min), (bits_hi >> fmt.mant_bits) + 1))
            exps.sort(key=lambda e: (abs(e - fmt.exp_bias), 1 if e < fmt.exp_bias else 0))
            if e_min == 0:
                exps.append(0)
            for e in exps:
                m_lo = 1 if e == 0 else 0
                m_hi = fmt.mant_mask
                if e == (pos_lo >> fmt.mant_bits):
                    m_lo = max(m_lo, pos_lo & fmt.mant_mask)
                if e == (bits_hi >> fmt.mant_bits):
                    m_hi = min(m_hi, bits_hi & fmt.mant_mask)
                out.append(ExpBucket(False, e, m_lo, m_hi))
        return out

    for fmt, sample_vals in (
        (_FMT_F64, [0.0, MIN_SUBNORMAL_F64, MIN_NORMAL_F64, 0.5, 1.0, 2.0, 100.0, DBL_MAX]),
        (_FMT_F32, [0.0, MIN_SUBNORMAL_F32, MIN_NORMAL_F32, 0.5, 1.0, 2.0, 100.0, FLT_MAX]),
    ):
        for i, lo in enumerate(sample_vals):
            for hi in sample_vals[i:]:
                want = _brute_buckets(fmt, lo, hi)
                got = ExpBuckets(fmt, lo, hi)
                assert got.length == len(want)
                for idx, b in enumerate(want):
                    assert got.get(idx) == b
                    if not b.is_zero:
                        assert got.index_of(b.e) == idx

    g_no_sub_64 = gen.float64(-1.0, 1.0, allow_subnormal=False)
    for seed in range(50):
        v = g_no_sub_64.draw(ChoiceSource.for_exploration(seed))
        assert v == 0.0 or abs(v) >= MIN_NORMAL_F64

    g_no_sub_32 = gen.float32(-1.0, 1.0, allow_subnormal=False)
    for seed in range(50):
        v = g_no_sub_32.draw(ChoiceSource.for_exploration(seed))
        assert v == 0.0 or abs(v) >= MIN_NORMAL_F32

    g_neg_zero_only = gen.float64(-0.0, -0.0, allow_neg_zero=False)
    for seed in range(20):
        v = g_neg_zero_only.draw(ChoiceSource.for_exploration(seed))
        assert v == 0.0 and math.copysign(1.0, v) > 0

    g_f32_no_nz = gen.float32(-1.0, 1.0, allow_neg_zero=False)
    for seed in range(100):
        v = g_f32_no_nz.draw(ChoiceSource.for_exploration(seed))
        assert not (v == 0.0 and math.copysign(1.0, v) < 0)
        assert bits_to_float32(float32_to_bits(v)) == v

    with pytest.raises(ValueError):
        gen.float64(1.0, 0.0)
    with pytest.raises(ValueError):
        gen.float64(math.nan, 1.0)
    with pytest.raises(ValueError):
        gen.float32(-1e300, 1e300)


def test_constant_copies_mutable_containers() -> None:
    g_list = gen.constant([1, 2, 3])
    a = g_list.draw(ChoiceSource.for_exploration(1))
    a.append(99)
    b = g_list.draw(ChoiceSource.for_exploration(2))
    assert b == [1, 2, 3]

    g_cf = gen.constant_from({"k": [1]}, {"k": [2]})
    d1 = g_cf.draw(ChoiceSource.for_replay(PlainTape(atoms=[Atom(0, 2, 0)], spans=[])))
    d1["k"].append(42)
    d2 = g_cf.draw(ChoiceSource.for_replay(PlainTape(atoms=[Atom(0, 2, 0)], spans=[])))
    assert d2 == {"k": [1]}


def test_combinators_and_collections_ergonomics() -> None:
    g_opt = gen.optional(gen.int(1, 10))
    vals = {g_opt.draw(ChoiceSource.for_exploration(s)) for s in range(40)}
    assert None in vals
    assert any(v is not None for v in vals)

    g_opt_sentinel = gen.nullable(gen.int(1, 5), nil=-1)
    assert g_opt_sentinel.draw(ChoiceSource.for_replay(PlainTape())) == -1

    g_dict = gen.dict(gen.alphanumeric(1, 4), gen.int(0, 10), 0, 5)
    for seed in range(20):
        d = g_dict.draw(ChoiceSource.for_exploration(seed))
        assert isinstance(d, dict) and len(d) <= 5

    g_set = gen.set(gen.int(0, 20), 0, 5)
    for seed in range(20):
        s = g_set.draw(ChoiceSource.for_exploration(seed))
        assert isinstance(s, set) and len(s) <= 5

    g_uniq = gen.unique_list(gen.int(0, 100), 2, 4, by=lambda x: x % 10)
    for seed in range(20):
        try:
            u = g_uniq.draw(ChoiceSource.for_exploration(seed))
        except FilterRejected:
            continue
        assert 2 <= len(u) <= 4
        assert len({x % 10 for x in u}) == len(u)

    g_cr = gen.char_range("\uD7FE", "\uE001")
    seen_cps = {ord(g_cr.draw(ChoiceSource.for_exploration(s))) for s in range(40)}
    assert seen_cps <= {0xD7FE, 0xD7FF, 0xE000, 0xE001}
    assert all(not (0xD800 <= cp <= 0xDFFF) for cp in seen_cps)

    g_so = gen.string_of(gen.char_range("0", "9"), 3, 6)
    for seed in range(15):
        s = g_so.draw(ChoiceSource.for_exploration(seed))
        assert 3 <= len(s) <= 6 and s.isdigit()

    g_lazy = gen.lazy(lambda: gen.int(5, 5))
    assert g_lazy.draw(ChoiceSource.for_exploration(1)) == 5

    args = draw_all_args([gen.int(1, 10), gen.bool()], ChoiceSource.for_exploration(9))
    assert len(args) == 2 and isinstance(args[0], int) and isinstance(args[1], bool)


def test_sample_and_regenerate_errors_and_edge_cases() -> None:
    assert sample(gen.int(0, 10), seed=42, count=0) == []

    impossible = gen.int(0, 10).filter(lambda x: x > 100, max_tries=1)
    with pytest.raises(SampleError, match="reject too much"):
        sample(impossible, seed=1, count=3)

    s = sample(gen.int(0, 100), seed=42, count=2)[0]
    assert regenerate(gen.int(0, 100), s.token) == s.value

    with pytest.raises(SampleError, match="reads different choices"):
        regenerate(gen.int(0, 200), s.token)

    with pytest.raises(SampleError, match="filter rejected"):
        regenerate(gen.int(0, 100).filter(lambda x: x != s.value, max_tries=1), s.token)

    with pytest.raises(TokenDecodeError):
        regenerate(gen.int(0, 100), "not_a_token")

    with pytest.raises(ValueError):
        sample(gen.int(0, 10), seed=-1, count=1)
    with pytest.raises(ValueError):
        sample(gen.int(0, 10), seed=0, count=-1)


def test_validation_and_remaining_edge_cases() -> None:
    with pytest.raises(ValueError):
        gen.bool(-0.1)
    with pytest.raises(ValueError):
        gen.bool(1.1)
    with pytest.raises(ValueError):
        gen.bool(math.nan)
    with pytest.raises(ValueError):
        gen.bool(True)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        gen.int(True, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gen.int(10, 5)
    with pytest.raises(ValueError):
        gen.int(0, 10, origin=11)
    with pytest.raises(ValueError):
        gen.int(0, U128_MAX + 1)
    with pytest.raises(ValueError):
        gen.int8(I8_MIN - 1, 0)
    with pytest.raises(ValueError):
        gen.uint8(0, U8_MAX + 1)
    with pytest.raises(ValueError):
        gen.int128(I128_MIN - 1, 0)
    with pytest.raises(ValueError):
        gen.uint128(-1, 10)

    wide_int = gen.int(-10**30, 10**30)
    for seed in range(20):
        v = wide_int.draw(ChoiceSource.for_exploration(seed))
        assert -10**30 <= v <= 10**30

    with pytest.raises(ValueError):
        gen.string(10, 5)
    with pytest.raises(ValueError):
        gen.string(-1, 5)
    with pytest.raises(ValueError):
        gen.string(charset="bogus")  # type: ignore[arg-type]
    assert len(gen.string(min_len=80).draw(ChoiceSource.for_exploration(1))) >= 80
    assert len(gen.bytes(min_len=80).draw(ChoiceSource.for_exploration(1))) >= 80
    assert len(gen.list(gen.constant(0), min_len=40).draw(ChoiceSource.for_exploration(1))) >= 40

    with pytest.raises(ValueError):
        gen.one_of()
    with pytest.raises(ValueError):
        gen.constant_from()
    with pytest.raises(ValueError):
        gen.frequency()
    with pytest.raises(ValueError):
        gen.frequency((0, gen.constant(1)))
    with pytest.raises(ValueError):
        gen.recursive(gen.constant(0), lambda s: s, max_depth=-1)
    with pytest.raises(ValueError):
        gen.int(0, 10).filter(lambda x: x > 0, max_tries=0)

    base = gen.constant(0)
    extend = lambda s: s.map(lambda d: d + 1)
    g_default = gen.recursive(base, extend)
    g_five = gen.recursive(base, extend, max_depth=5)
    g_four = gen.recursive(base, extend, max_depth=4)
    found_depth_five = False
    for seed in range(2000):
        s_def = ChoiceSource.for_exploration(seed)
        s_5 = ChoiceSource.for_exploration(seed)
        v_def = g_default.draw(s_def)
        v_5 = g_five.draw(s_5)
        assert v_def == v_5
        assert s_def.finish() == s_5.finish()
        if v_def == 5:
            found_depth_five = True
            v_4 = g_four.draw(ChoiceSource.for_exploration(seed))
            assert v_4 == 4
            break
    assert found_depth_five

    dup_dict = gen.dict(
        gen.one_of(gen.label("k1", gen.constant("a")), gen.label("k2", gen.constant("b"))),
        gen.label("v", gen.int(0, 5)),
        min_len=0,
        max_len=4,
    )
    for seed in range(30):
        src = ChoiceSource.for_exploration(seed)
        d = dup_dict.draw(src)
        assert len(src.labels) == 2 * len(d)

    impossible_dict = gen.dict(gen.constant("only"), gen.int(0, 5), min_len=2, max_len=3)
    with pytest.raises(FilterRejected):
        impossible_dict.draw(ChoiceSource.for_exploration(1))

    multi_label_gen = gen.tuple(
        gen.label("b", gen.constant(1)),
        gen.label("a", gen.constant(2)),
        gen.label("b", gen.constant(3)),
    )
    sampled = sample(multi_label_gen, seed=5, count=1)
    assert sampled[0].labels == ["b", "a"]

    with pytest.raises(ValueError):
        ChoiceSource.for_replay([1, 2])
    with pytest.raises(ValueError):
        ChoiceSource.for_replay([5, 5, 0])
    rep_src = ChoiceSource.for_replay((1, 2, 0))
    with pytest.raises(RuntimeError):
        rep_src.below(2)
    with pytest.raises(RuntimeError):
        rep_src.chance(0.5)
    with pytest.raises(RuntimeError):
        rep_src.weighted_index((1, 2))
    assert rep_src.draw_atom(2, 0) == 1

    exp_src = ChoiceSource.for_exploration(7)
    assert 0 <= exp_src.below(10) < 10
    assert exp_src.weighted_index((1, 3)) in (0, 1)


def test_planted_bugs_are_caught() -> None:
    g = gen.int(0, 100)
    s = sample(g, seed=123, count=1)[0]
    assert regenerate(g, s.token) == s.value
    src = ChoiceSource.for_exploration(123)
    g.draw_arg(src)
    good_words = src.words()
    mutated = list(good_words)
    mutated[1] = 200
    assert not same_choices(good_words, mutated)
    assert replay_tape_mismatch(good_words, mutated) is not None

    alnum_src = ChoiceSource.for_exploration(42, bias_enabled=True)
    good_str = gen.alphanumeric(1, 8).draw(alnum_src)
    buggy_rng = PrngStream(42)
    _ = buggy_rng.below(8)
    buggy_src = ChoiceSource.for_exploration(buggy_rng, bias_enabled=True)
    buggy_str = gen.alphanumeric(1, 8).draw(buggy_src)
    assert buggy_str != good_str or buggy_src.finish() != alnum_src.finish()

    tiny_neg_f64 = bits_to_float64(0x8000_0000_0000_0001)
    narrowed = bits_to_float32(float32_to_bits(tiny_neg_f64))
    assert narrowed == 0.0 and math.copysign(1.0, narrowed) < 0
    for seed in range(50):
        v = gen.float32(-1.0, 1.0, allow_neg_zero=False).draw(ChoiceSource.for_exploration(seed))
        assert not (v == 0.0 and math.copysign(1.0, v) < 0)


def test_constant_copies_stdlib_collections() -> None:
    import collections

    orig_deque: collections.deque[int] = collections.deque([1, 2], maxlen=5)
    g_deque = gen.constant(orig_deque)
    d1 = g_deque.draw(ChoiceSource.for_exploration(1))
    d2 = g_deque.draw(ChoiceSource.for_exploration(2))
    assert d1 is not orig_deque and d2 is not orig_deque and d1 is not d2
    assert d1.maxlen == 5 and d2.maxlen == 5
    d1.append(99)
    assert list(d2) == [1, 2]
    assert list(orig_deque) == [1, 2]

    orig_counter = collections.Counter({"a": 1})
    g_counter = gen.constant(orig_counter)
    c1 = g_counter.draw(ChoiceSource.for_exploration(1))
    c2 = g_counter.draw(ChoiceSource.for_exploration(2))
    assert type(c1) is collections.Counter and c1 is not c2
    c1["b"] = 3
    assert c2 == collections.Counter({"a": 1})

    orig_od = collections.OrderedDict([("x", [1]), ("y", [2])])
    g_od = gen.constant(orig_od)
    od1 = g_od.draw(ChoiceSource.for_exploration(1))
    od2 = g_od.draw(ChoiceSource.for_exploration(2))
    assert type(od1) is collections.OrderedDict and od1 is not od2
    od1["x"].append(7)
    assert od2["x"] == [1]

    orig_dd: collections.defaultdict[str, list[int]] = collections.defaultdict(list, {"k": [1]})
    g_dd = gen.constant(orig_dd)
    dd1 = g_dd.draw(ChoiceSource.for_exploration(1))
    dd2 = g_dd.draw(ChoiceSource.for_exploration(2))
    assert type(dd1) is collections.defaultdict and dd1.default_factory is list
    dd1["k"].append(9)
    dd1["missing"].append(4)
    assert dict(dd2) == {"k": [1]}

    orig_ud = collections.UserDict({"a": [1]})
    g_ud = gen.constant(orig_ud)
    ud1 = g_ud.draw(ChoiceSource.for_exploration(1))
    ud2 = g_ud.draw(ChoiceSource.for_exploration(2))
    assert type(ud1) is collections.UserDict and ud1 is not ud2
    ud1["a"].append(5)
    assert ud2["a"] == [1]

    orig_ul = collections.UserList([[1], [2]])
    g_ul = gen.constant(orig_ul)
    ul1 = g_ul.draw(ChoiceSource.for_exploration(1))
    ul2 = g_ul.draw(ChoiceSource.for_exploration(2))
    assert type(ul1) is collections.UserList and ul1 is not ul2
    ul1[0].append(8)
    assert ul2[0] == [1]


def test_set_and_dict_deduplicate_equal_python_keys() -> None:
    k = gen.constant_from(0, 0.0, False, 1, 1.0, True)
    g_set = gen.set(k, 2, 2)
    g_dict = gen.dict(k, gen.int(1, 9), 2, 2)

    for s in sample(g_set, seed=1, count=20):
        assert len(s.value) == 2
        assert regenerate(g_set, s.token) == s.value

    for s in sample(g_dict, seed=1, count=20):
        assert len(s.value) == 2
        assert regenerate(g_dict, s.token) == s.value

    # Only one distinct Python key exists among (1, 1.0, True), so min_len=2 must reject.
    impossible_set = gen.set(gen.constant_from(1, 1.0, True), 2, 2)
    with pytest.raises(SampleError):
        sample(impossible_set, seed=1, count=1)

    impossible_dict = gen.dict(gen.constant_from(0, 0.0, False), gen.int(1, 9), 2, 2)
    with pytest.raises(SampleError):
        sample(impossible_dict, seed=1, count=1)

    # First value for a key must win in gen.dict (not overwritten by a duplicate numeric key).
    g_nan_set = gen.set(gen.constant_from(float("nan"), 1.0), 1, 2)
    for s in sample(g_nan_set, seed=7, count=15):
        nan_count = sum(1 for v in s.value if isinstance(v, float) and math.isnan(v))
        assert nan_count <= 1
