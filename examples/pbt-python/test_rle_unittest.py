from __future__ import annotations

from pathlib import Path
import sys
import unittest

_HERE = Path(__file__).resolve().parent
_PBT_SRC = _HERE.parents[1] / "pbt" / "python" / "src"
for _p in (str(_HERE), str(_PBT_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
