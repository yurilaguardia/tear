from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if importlib.util.find_spec("tear_pbt") is None:
    _PBT_SRC = _HERE.parents[1] / "pbt" / "python" / "src"
    if _PBT_SRC.is_dir() and str(_PBT_SRC) not in sys.path:
        sys.path.append(str(_PBT_SRC))

from tear_pbt import collect, cover, example, gen, given, settings, target

from rle import decode, encode

_RUN_STRING = gen.list(
    gen.tuple(gen.char("ascii_printable"), gen.int(1, 20)),
    min_len=0,
    max_len=8,
).map(lambda runs: "".join(ch * count for ch, count in runs))


@given(_RUN_STRING)
@example("")
@example("a:b\\c")
@cover("multi-char", 20)
@settings(seed=42, max_runs=100)
def test_rle_roundtrip(text: str) -> None:
    collect("empty" if len(text) == 0 else "multi-char")
    target(len(text), "length")
    assert decode(encode(text)) == text


@given(gen.int(0, 1000))
@settings(seed=7, max_runs=100)
def test_threshold_shrinks_identically(n: int) -> None:
    if os.environ.get("PLANT_BUG") == "1":
        assert n < 42, f"value {n} reached threshold 42"
    else:
        assert n >= 0
