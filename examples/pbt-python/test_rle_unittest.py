from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if importlib.util.find_spec("tear_pbt") is None:
    _PBT_SRC = _HERE.parents[1] / "pbt" / "python" / "src"
    if _PBT_SRC.is_dir() and str(_PBT_SRC) not in sys.path:
        sys.path.append(str(_PBT_SRC))

from tear_pbt import gen, given, settings

from rle import decode, encode


class TestRleUnittest(unittest.TestCase):
    @given(
        gen.list(
            gen.tuple(gen.char("alphanumeric"), gen.int(1, 15)),
            min_len=0,
            max_len=6,
        ).map(lambda runs: "".join(ch * count for ch, count in runs))
    )
    @settings(seed=42, max_runs=100)
    def test_roundtrip(self, text: str) -> None:
        self.assertEqual(decode(encode(text)), text)


if __name__ == "__main__":
    unittest.main()
