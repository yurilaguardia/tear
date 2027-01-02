from __future__ import annotations

from typing import Any

from tear_pbt._core import (
    ArchiveProposalSkipped,
    FailureOrigin,
    PrngStream,
    TAG_RUN_INDEX,
    TargetArchive,
    derive_subseed,
    token_decode,
    token_encode,
)
from tear_pbt.report import PropertyFailureError, UsageError
from tear_pbt.runner import Property, TrialContext, fail, target
from tear_pbt.source import ChoiceSource, DataTooLarge, FilterRejected
from .dsl import (
    build_dsl_gen,
    encode_dsl_json_value,
    eval_top_level_dsl_gen,
    parse_dsl_float,
)
from .predicates import (
    eval_candidate,
    eval_failure_predicate,
    same_origin,
    shrink_with_session,
)


def eval_target_score(val: Any, fn_spec: dict[str, Any]) -> float:
    op = str(fn_spec["op"])
    if op == "intVal":
        return float(val)
    if op == "negAbsDiff":
        return -abs(float(val) - float(fn_spec["target"]))
    if op == "tupleElem":
        return float(val[int(fn_spec["index"])])
    if op == "pairWeightedSum":
        return float(fn_spec["w0"]) * float(val[0]) + float(fn_spec["w1"]) * float(val[1])
    if op == "stringScalarLen":
        return float(len(str(val)))
    if op == "constantScore":
        return parse_dsl_float(fn_spec["value"])
    raise ValueError(f"Unknown target score op: {op}")


def _trial_scores(
    val: Any, targets_spec: list[dict[str, Any]]
) -> dict[str, float]:
    cx = TrialContext()
    for t in targets_spec:
        cx.target(eval_target_score(val, t["fn"]), str(t["label"]))
    scores: dict[str, float] = {}
    for label, raw in cx.targets:
        score = 0.0 if raw == 0 else raw
        prev = scores.get(label)
        if prev is None or score > prev:
            scores[label] = score
    return scores


def run_targeting_case(c: dict[str, Any]) -> dict[str, Any]:
    seed = int(str(c["seed"]))
    max_runs = int(c["maxRuns"])
    target_steps = int(c["targetSteps"])
    max_shrink_trials = int(c.get("maxShrinkTrials", 1000))
    gen_spec = c["generator"]
    gen_kind = str(gen_spec["kind"])
    targets_spec = c["targets"]
    pred_spec = c.get("failurePredicate")

    def shrink_and_format(
        failed_phase: str,
        failed_step: int,
        trial_seed: int,
        src: ChoiceSource,
        init_origin: FailureOrigin,
        phase4_steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        confirmed = eval_candidate(list(src.words()), gen_spec, pred_spec)
        if confirmed.origin is None or not same_origin(confirmed.origin, init_origin):
            raise RuntimeError("Confirmation replay diverged in targeting case")
        shrunk = shrink_with_session(
            confirmed.src.output,
            confirmed.value,
            init_origin,
            max_shrink_trials,
            lambda atoms: eval_candidate(atoms, gen_spec, pred_spec),
        )
        return {
            "status": "failed",
            "failedPhase": failed_phase,
            "failedStep": failed_step,
            "phase4Steps": phase4_steps,
            "minimalValue": encode_dsl_json_value(shrunk.best_value, gen_kind),
            "minimalTape": shrunk.best_tape.to_json(),
            "minimalToken": token_encode(trial_seed, shrunk.best_tape),
        }

    with TargetArchive() as archive:
        value_by_label: dict[str, Any] = {}
        valid_runs = 0
        max_attempts = max_runs * 10

        for attempt in range(max_attempts):
            if valid_runs >= max_runs:
                break
            trial_seed = derive_subseed(seed, attempt, TAG_RUN_INDEX)
            src = ChoiceSource.for_exploration(trial_seed, bias_enabled=True)
            try:
                val = eval_top_level_dsl_gen(src, gen_spec)
            except (FilterRejected, DataTooLarge):
                continue
            try:
                scores = _trial_scores(val, targets_spec)
            except UsageError:
                return {"status": "usageError"}
            if pred_spec is not None:
                orig = eval_failure_predicate(val, pred_spec)
                if orig is not None:
                    return shrink_and_format("phase3", attempt, trial_seed, src, orig, [])
            valid_runs += 1
            for label in archive.merge(src.words(), src.spans(), trial_seed, scores):
                value_by_label[label] = val

        phase4_steps: list[dict[str, Any]] = []
        if not archive.is_empty and target_steps > 0:
            for step in range(target_steps):
                mut = archive.propose(seed, step)
                if mut is None:
                    break
                if isinstance(mut, ArchiveProposalSkipped):
                    phase4_steps.append({"step": step, "label": mut.label, "status": "skipped"})
                    continue
                src = ChoiceSource.for_replay(
                    mut.atoms, fallback=PrngStream(mut.fallback_state)
                )
                try:
                    val = eval_top_level_dsl_gen(src, gen_spec)
                except (FilterRejected, DataTooLarge):
                    phase4_steps.append({"step": step, "label": mut.label, "status": "rejected"})
                    continue
                try:
                    scores = _trial_scores(val, targets_spec)
                except UsageError:
                    return {"status": "usageError"}
                if pred_spec is not None:
                    orig = eval_failure_predicate(val, pred_spec)
                    if orig is not None:
                        return shrink_and_format(
                            "phase4", step, mut.mut_seed, src, orig, phase4_steps
                        )
                phase4_steps.append(
                    {
                        "step": step,
                        "label": mut.label,
                        "status": "ok",
                        "value": encode_dsl_json_value(val, gen_kind),
                        "scores": scores,
                    }
                )
                for label in archive.merge(src.words(), src.spans(), mut.mut_seed, scores):
                    value_by_label[label] = val

        best_by_label: dict[str, Any] = {}
        for entry in archive.best():
            best_by_label[entry.label] = {
                "score": entry.score,
                "value": encode_dsl_json_value(value_by_label[entry.label], gen_kind),
                "tape": entry.tape.to_json(),
            }
        return {
            "status": "ok",
            "phase4Steps": phase4_steps,
            "bestByLabel": best_by_label,
        }


def run_campaign_token_case(campaign: dict[str, Any]) -> dict[str, Any]:
    seed = int(str(campaign["seed"]))
    max_runs = int(campaign["maxRuns"])
    target_steps = int(campaign.get("targetSteps", 0))
    max_shrink_trials = int(campaign.get("maxShrinkTrials", 1000))
    gen_spec = campaign["generator"]
    targets_spec = campaign.get("targets") or []
    pred_spec = campaign["failurePredicate"]

    g = build_dsl_gen(gen_spec)

    def prop_fn(val: Any) -> None:
        for t in targets_spec:
            target(eval_target_score(val, t["fn"]), str(t["label"]))
        orig = eval_failure_predicate(val, pred_spec)
        if orig is not None:
            fail("planted campaign failure", origin=orig)

    try:
        Property([g], prop_fn).check(
            test_id="campaign-token",
            seed=seed,
            max_runs=max_runs,
            target_steps=target_steps,
            max_shrink_trials=max_shrink_trials,
            failure_dir="none",
            env={},
        )
    except PropertyFailureError as err:
        if err.token:
            dec = token_decode(err.token)
            return {
                "valid": True,
                "decoded": dec.to_json(),
                "reencoded": err.token,
            }
        raise
    raise RuntimeError("Expected campaign token case to fail")
