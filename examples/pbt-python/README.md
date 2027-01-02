# Python Property-Based Testing Example (`pbt-python`)

A standalone example using `tear_pbt` with both `pytest` and `unittest`.

`rle.py` implements a run-length encoder/decoder. When `PLANT_BUG=1` is set, `decode()` truncates multi-digit run counts to their first digit, so any run of 10 or more identical characters fails round-tripping and shrinks to `"aaaaaaaaaa"` (ten `'a'`s). `test_threshold_shrinks_identically` also demonstrates shrinking an integer failure to `42` and producing a cross-language `tpbt2_` replay token.

## Running

```sh
# Passing runs (pytest and unittest)
pytest examples/pbt-python/test_rle.py
python3 -m unittest discover -s examples/pbt-python -p "test_rle_unittest.py"

# Planted bug: finds the failure, shrinks to the minimal counterexample,
# saves to .tear-failures/, and prints a pasteable PBT_REPLAY command
PLANT_BUG=1 pytest examples/pbt-python/test_rle.py

# Replay a failure token directly (scoped to the one failing test)
PLANT_BUG=1 PBT_REPLAY=tpbt2_... pytest examples/pbt-python/test_rle.py::test_threshold_shrinks_identically
```
