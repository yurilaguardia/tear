from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from tear_pbt._core import (
    FailureOrigin,
    PlainTape,
    ShrinkDone,
    ShrinkSession,
    TAG_RUN_INDEX,
    derive_subseed,
    token_encode,
)
from tear_pbt.source import ChoiceSource, DataTooLarge, FilterRejected
from .dsl import encode_dsl_json_value, eval_top_level_dsl_gen


@dataclass(frozen=True)
class CandidateResult:
    origin: FailureOrigin | None
    src: ChoiceSource
    value: Any


@dataclass(frozen=True)
class ShrinkResult:
    best_tape: PlainTape
    best_value: Any
    trials: int
    secondary: list[tuple[FailureOrigin, Any, PlainTape]]


def same_origin(a: FailureOrigin, b: FailureOrigin) -> bool:
    return a.property == b.property and a.operator == b.operator and a.verdict == b.verdict


def eval_candidate(
    atoms: Sequence[int],
    gen_spec: dict[str, Any],
    pred_spec: dict[str, Any] | None,
) -> CandidateResult:
    src = ChoiceSource.for_replay(atoms)
    try:
        value = eval_top_level_dsl_gen(src, gen_spec)
        origin = eval_failure_predicate(value, pred_spec) if pred_spec is not None else None
        return CandidateResult(origin=origin, src=src, value=value)
    except (FilterRejected, DataTooLarge):
        return CandidateResult(origin=None, src=src, value=None)


def shrink_with_session(
    tape: PlainTape,
    value: Any,
    origin: FailureOrigin,
    max_trials: int,
    run_candidate: Callable[[Sequence[int]], CandidateResult],
    max_stalls: int = 200,
) -> ShrinkResult:
    values: list[Any] = [value]
    with ShrinkSession(
        tape.words(),
        tape.spans,
        origin,
        0,
        max_trials,
        max_stalls,
    ) as session:
        while True:
            step = session.next()
            if isinstance(step, ShrinkDone):
                sec = [
                    (s.origin, values[s.value], s.tape)
                    for s in step.secondary
                ]
                return ShrinkResult(
                    best_tape=step.best_tape,
                    best_value=values[step.best_value],
                    trials=step.trials,
                    secondary=sec,
                )
            cand = run_candidate(step)
            if cand.origin is not None:
                handle = len(values)
                values.append(cand.value)
                failed: tuple[FailureOrigin, int] | None = (cand.origin, handle)
            else:
                failed = None
            session.report(cand.src.words(), cand.src.spans(), failed)


def _deep_int_sum(node: Any) -> int:
    if isinstance(node, bool):
        return 0
    if isinstance(node, int):
        return node
    if isinstance(node, (list, tuple)):
        return sum(_deep_int_sum(c) for c in node)
    if isinstance(node, dict):
        return sum(_deep_int_sum(c) for c in node.values())
    return 0


def _leaf_sum(node: Any) -> int:
    if isinstance(node, int) and not isinstance(node, bool):
        return node
    return sum(_leaf_sum(c) for c in node["branch"])


def eval_failure_predicate(
    val: Any,
    pred: dict[str, Any],
) -> FailureOrigin | None:
    op = str(pred["op"])
    origin = FailureOrigin(
        property=str(pred["property"]) if "property" in pred else "default",
        operator=str(pred["operator"]) if "operator" in pred else "assertion",
        verdict=str(pred["verdict"]) if "verdict" in pred else "assertionFailed",
    )

    if op == "intGe":
        return origin if int(val) >= int(pred["threshold"]) else None
    if op == "intLe":
        return origin if int(val) <= int(pred["threshold"]) else None
    if op == "intEq":
        return origin if int(val) == int(pred["value"]) else None
    if op == "firstGeOrSecondGe":
        return (
            origin
            if int(val[0]) >= int(pred["minFirst"])
            or int(val[1]) >= int(pred["minSecond"])
            else None
        )
    if op == "reverseNotEqual":
        seq = list(val)
        return origin if seq != seq[::-1] else None
    if op == "arraySumGe":
        min_count = int(pred.get("minCount", 1))
        if len(val) < min_count:
            return None
        return origin if sum(val) >= int(pred["threshold"]) else None
    if op == "pairSumGe":
        return origin if (val[0] + val[1]) >= int(pred["threshold"]) else None
    if op == "coupledEqualGe":
        return (
            origin
            if val[0] == val[1] and val[0] >= int(pred["threshold"])
            else None
        )
    if op == "hasDuplicate":
        try:
            return origin if len(set(val)) != len(val) else None
        except TypeError:
            for i in range(len(val)):
                for j in range(i + 1, len(val)):
                    if val[i] == val[j]:
                        return origin
            return None
    if op == "notSorted":
        for i in range(len(val) - 1):
            if val[i] > val[i + 1]:
                return origin
        return None
    if op == "nestedTotalLenGe":
        return origin if sum(len(sub) for sub in val) >= int(pred["threshold"]) else None
    if op == "containsSubstring":
        return origin if str(pred["sub"]) in str(val) else None
    if op == "unicodeNonAscii":
        return origin if any(ord(ch) >= 128 for ch in str(val)) else None
    if op == "unicodeAstral":
        return origin if any(ord(ch) >= 0x10000 for ch in str(val)) else None
    if op == "floatGe":
        f = float(val)
        if math.isnan(f):
            return None
        return origin if f >= float(pred["threshold"]) else None
    if op == "floatIsNan":
        return origin if math.isnan(float(val)) else None
    if op == "recordConstraint":
        ok = (
            val["active"] is True
            and int(val["count"]) >= int(pred["minCount"])
            and len(str(val["tag"])) >= int(pred["minTagLen"])
        )
        return origin if ok else None
    if op == "flatMapDiffGe":
        return (
            origin
            if int(val[0]) >= int(pred["minLo"])
            and (int(val[1]) - int(val[0])) >= int(pred["threshold"])
            else None
        )
    if op == "treeLeavesSumGe":
        return origin if _leaf_sum(val) >= int(pred["threshold"]) else None
    if op == "deepIntSumGe":
        return origin if _deep_int_sum(val) >= int(pred["threshold"]) else None
    if op == "bytesSumGe":
        return origin if sum(val) >= int(pred["threshold"]) else None
    if op == "multiBug":
        for branch in pred["branches"]:
            res = eval_failure_predicate(val, branch)
            if res is not None:
                return res
        return None
    raise ValueError(f"Unknown failurePredicate op: {op}")


def run_shrinking_case(c: dict[str, Any]) -> dict[str, Any]:
    seed = int(str(c["seed"]))
    max_runs = int(c["maxRuns"])
    max_shrink_trials = int(c["maxShrinkTrials"])
    gen_spec = c["generator"]
    pred_spec = c["failurePredicate"]

    found: tuple[ChoiceSource, FailureOrigin, int] | None = None
    max_attempts = max_runs * 10
    valid_runs = 0
    for attempt in range(max_attempts):
        if valid_runs >= max_runs:
            break
        run_seed = derive_subseed(seed, attempt, TAG_RUN_INDEX)
        src = ChoiceSource.for_exploration(run_seed, bias_enabled=True)
        try:
            val = eval_top_level_dsl_gen(src, gen_spec)
        except (FilterRejected, DataTooLarge):
            continue
        orig = eval_failure_predicate(val, pred_spec)
        if orig is not None:
            found = (src, orig, run_seed)
            break
        valid_runs += 1

    if found is None:
        raise RuntimeError(f"Planted failure not found within maxRuns={max_runs}")

    found_src, found_origin, found_seed = found
    confirmed = eval_candidate(list(found_src.words()), gen_spec, pred_spec)
    if confirmed.origin is None or not same_origin(confirmed.origin, found_origin):
        raise RuntimeError("Confirmation replay diverged on deterministic fixture")

    res = shrink_with_session(
        confirmed.src.output,
        confirmed.value,
        found_origin,
        max_shrink_trials,
        lambda atoms: eval_candidate(atoms, gen_spec, pred_spec),
    )
    gen_kind = str(gen_spec["kind"])
    return {
        "minimalValue": encode_dsl_json_value(res.best_value, gen_kind),
        "minimalTape": res.best_tape.to_json(),
        "minimalToken": token_encode(found_seed, res.best_tape),
        "secondaryMinimalValues": [
            encode_dsl_json_value(sec_val, gen_kind) for _, sec_val, _ in res.secondary
        ],
    }
