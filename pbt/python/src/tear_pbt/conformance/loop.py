from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from tear_pbt._core import token_decode
from tear_pbt.failure_db import sanitize_test_id
from tear_pbt.report import HealthCheckError, PropertyFailureError, RunReport, UsageError
from tear_pbt.runner import Property, assume, fail, reset_replay_claims
from tear_pbt.source import ChoiceSource
from .dsl import build_dsl_gen, encode_dsl_json_value, eval_top_level_dsl_gen
from .predicates import eval_failure_predicate


def run_loop_case(c: dict[str, Any]) -> dict[str, Any]:
    reset_replay_claims()
    tmp_dir = Path(tempfile.mkdtemp(prefix="tear-pbt-loop-"))
    try:
        test_id = str(c["testId"])
        file_path = tmp_dir / sanitize_test_id(test_id)
        replay = c.get("replay") if isinstance(c.get("replay"), str) else None
        profile = c.get("profile") if isinstance(c.get("profile"), str) else None
        saved = c.get("saved") or []
        if saved:
            lines = [
                json.dumps(
                    {
                        "v": 1,
                        "testId": e.get("testId", test_id),
                        "origin": e["origin"],
                        "token": e["token"],
                        "flaky": e["flaky"],
                        "recordedAt": "",
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                for e in saved
            ]
            file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        def read_saved() -> list[dict[str, Any]]:
            if not file_path.exists():
                return []
            out: list[dict[str, Any]] = []
            for raw_line in file_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                e = json.loads(line)
                out.append(
                    {
                        "testId": e["testId"],
                        "origin": e["origin"],
                        "token": e["token"],
                        "flaky": e["flaky"],
                    }
                )
            return out

        gen_spec = c["generator"]
        assume_pred = c.get("assumePredicate")
        failure_pred = c.get("failurePredicate")
        env: dict[str, str] = {}
        if replay is not None:
            env["PBT_REPLAY"] = replay
        if profile is not None:
            env["PBT_PROFILE"] = profile

        def prop_fn(val: Any) -> None:
            if assume_pred is not None and eval_failure_predicate(val, assume_pred) is not None:
                assume(False)
            origin = eval_failure_predicate(val, failure_pred) if failure_pred is not None else None
            if origin is not None:
                fail("planted failure", origin=origin)

        verdict = "passed"
        report: RunReport | None = None
        token: str | None = None
        reported_seed: int | None = None

        try:
            report = Property([build_dsl_gen(gen_spec)], prop_fn).check(
                test_id=test_id,
                seed=int(str(c["seed"])),
                max_runs=int(c["maxRuns"]),
                target_steps=0,
                max_shrink_trials=int(c["maxShrinkTrials"]),
                failure_dir=str(tmp_dir),
                env=env,
            )
        except PropertyFailureError as err:
            verdict = err.details.verdict_label
            token = err.token
            report = err.report
            reported_seed = err.details.seed
        except HealthCheckError as err:
            verdict = err.code
            report = err.report
            reported_seed = err.details.seed
        except UsageError as err:
            msg = str(err)
            if msg.startswith("replay tape aborted"):
                verdict = "ReplayRejected"
            elif msg.startswith("this token") or "this token doesn't match" in msg:
                verdict = "ReplayMismatch"
            else:
                raise
        except ValueError as err:
            msg = str(err)
            if "requires PBT_REPLAY" in msg:
                verdict = "MissingReplayToken"
            elif "Unknown PBT profile" in msg:
                verdict = "InvalidProfile"
            else:
                raise

        if reported_seed is not None:
            seed_val = reported_seed
        elif report is not None:
            seed_val = report.seed
        elif replay is not None:
            seed_val = token_decode(replay).seed
        else:
            seed_val = 0

        if token is None:
            minimal_value = None
        else:
            dec = token_decode(token)
            val = eval_top_level_dsl_gen(ChoiceSource.for_replay(dec.tape), gen_spec)
            minimal_value = encode_dsl_json_value(val, str(gen_spec["kind"]))

        stats = (
            [
                {
                    "category": s.category,
                    "tag": s.tag,
                    "runs": s.runs,
                    "hits": s.hits,
                }
                for s in report.statistics
            ]
            if report is not None
            else []
        )

        return {
            "verdict": verdict,
            "seed": str(seed_val),
            "runs": report.runs if report is not None else 0,
            "rejected": report.rejected if report is not None else 0,
            "statistics": stats,
            "token": token,
            "minimalValue": minimal_value,
            "saved": read_saved(),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
