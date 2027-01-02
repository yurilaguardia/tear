from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from tear_pbt._core import (
    IdentityInput,
    PlainTape,
    PrngStream,
    TokenDecodeError,
    derive_subseed,
    rank_of,
    reencode_token,
    token_decode,
    token_encode,
    value_of_rank,
)
from tear_pbt.conformance.dsl import (
    build_dsl_gen,
    encode_dsl_json_value,
    eval_top_level_dsl_gen,
)
from tear_pbt.conformance.loop import run_loop_case
from tear_pbt.conformance.predicates import run_shrinking_case
from tear_pbt.conformance.targeting import run_campaign_token_case, run_targeting_case
from tear_pbt.sample import regenerate, sample
from tear_pbt.source import ChoiceSource, FilterRejected

CAPABILITIES = [
    "prng",
    "generators",
    "tokens",
    "targeting",
    "shrinking",
    "loop",
    "int128",
    "nonzero",
    "float32",
    "loop-seed",
    "loop-profile",
    "loop-test-ids",
]


def _run_prng_case(c: dict[str, Any]) -> dict[str, Any]:
    op = str(c["op"])
    if op == "sequence":
        rng = PrngStream(int(str(c["seed"])))
        u64s = [str(rng.next_u64()) for _ in range(int(c["count"]))]
        return {"u64s": u64s, "endState": str(rng.state)}
    if op == "below":
        rng = PrngStream(int(str(c["seed"])))
        width = int(str(c["width"]))
        u64s = [str(rng.below(width)) for _ in range(int(c["count"]))]
        return {"u64s": u64s, "endState": str(rng.state)}
    if op == "chance":
        rng = PrngStream(int(str(c["seed"])))
        p = float(c["p"])
        bools = [rng.chance(p) for _ in range(int(c["count"]))]
        return {"bools": bools, "endState": str(rng.state)}
    if op == "weighted_index":
        rng = PrngStream(int(str(c["seed"])))
        weights = [int(w) for w in c["weights"]]
        indices = [rng.weighted_index(weights) for _ in range(int(c["count"]))]
        return {"indices": indices, "endState": str(rng.state)}
    if op == "derive_subseed":
        sub = derive_subseed(
            int(str(c["seed"])),
            int(str(c["index"])),
            int(str(c["streamTag"])),
        )
        return {"u64": str(sub)}
    if op == "atom_rank":
        val = int(str(c["value"]))
        width = int(str(c["width"]))
        toward = int(str(c["shrinkToward"]))
        r = rank_of(val, width, toward)
        rt = value_of_rank(r, width, toward)
        return {"rank": str(r), "roundtripValue": str(rt)}
    raise ValueError(f"Unknown prng op: {op}")


def _run_generator_case(c: dict[str, Any]) -> dict[str, Any]:
    gspec = c["generator"]
    mode = str(c["mode"])
    if mode == "seed":
        src = ChoiceSource.for_exploration(
            int(str(c["seed"])),
            bias_enabled=bool(c.get("bias", True)),
        )
    else:
        src = ChoiceSource.for_replay(PlainTape.from_json(c["inputTape"]))
    try:
        val = eval_top_level_dsl_gen(src, gspec)
        return {
            "status": "ok",
            "value": encode_dsl_json_value(val, str(gspec["kind"])),
            "tape": src.output.to_json(),
        }
    except FilterRejected:
        return {"status": "rejected"}


def _run_token_case(c: dict[str, Any]) -> dict[str, Any]:
    mode = c.get("mode")
    if mode == "campaign":
        return run_campaign_token_case(c["campaign"])
    if mode == "sample":
        spec = c["sample"]
        g = build_dsl_gen(spec["generator"])
        drawn = sample(g, int(str(spec["seed"])), int(spec["count"]))
        picked = drawn[int(spec["index"])]
        again = regenerate(g, picked.token)
        if json.dumps(encode_dsl_json_value(again), sort_keys=True) != json.dumps(
            encode_dsl_json_value(picked.value), sort_keys=True
        ):
            raise RuntimeError("regenerate returned a different value than sample")
        return {
            "valid": True,
            "decoded": token_decode(picked.token).to_json(),
            "reencoded": picked.token,
        }
    if mode == "identity":
        ident = c["identity"]
        tape = PlainTape.from_json(c["tape"])
        tok = token_encode(
            int(str(c["seed"])),
            tape,
            identity=IdentityInput(name=str(ident["name"]), file=ident.get("file")),
        )
        return {"valid": True, "token": tok, "reencoded": tok}

    tok = str(c["token"])
    try:
        dec = token_decode(tok)
        return {
            "valid": True,
            "decoded": dec.to_json(),
            "reencoded": reencode_token(dec),
        }
    except TokenDecodeError:
        return {"valid": False}


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        if op == "hello":
            resp: dict[str, Any] = {
                "ok": True,
                "language": "python",
                "capabilities": CAPABILITIES,
            }
        elif op == "run_case":
            family = str(req["family"])
            case_obj = req["case"]
            case_id = str(case_obj["id"])
            try:
                if family == "prng":
                    result = _run_prng_case(case_obj)
                elif family == "generators":
                    result = _run_generator_case(case_obj)
                elif family == "tokens":
                    result = _run_token_case(case_obj)
                elif family == "targeting":
                    result = run_targeting_case(case_obj)
                elif family == "shrinking":
                    result = run_shrinking_case(case_obj)
                elif family == "loop":
                    result = run_loop_case(case_obj)
                else:
                    resp = {"id": case_id, "ok": False, "error": f"Unsupported family: {family}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue
                resp = {"id": case_id, "ok": True, "result": result}
            except Exception as err:
                resp = {"id": case_id, "ok": False, "error": str(err)}
        else:
            resp = {"ok": False, "error": f"Unknown op: {op}"}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
