# `tear-pbt` (Python)

Property-based testing for Python backed by `tear-pbt-core`: generate inputs, check a property across them, and shrink a failing input to a minimal counterexample with a cross-language `tpbt2_` replay token.

Generators, your property, settings, failure-file I/O, and report formatting are pure Python (`>= 3.11`, zero runtime dependencies). The engine behind them (SplitMix64 PRNG, the 5-phase run loop, shrinking, tokens, failure-database merge/prune, statistics, coverage, and targeting) is `tear-pbt-core`, loaded through `crates/tear-pbt-ffi`'s C ABI via `ctypes`. Same seeds draw the same values, shrinking reaches the same minimum, and `tpbt2_` (and `tpbt1_`) tokens replay across Python, TypeScript, Rust, and Swift.

---

## Quick Start

### With `pytest`

```python
from tear_pbt import assume, collect, cover, example, gen, given, target

@given(gen.string(min_len=0, max_len=32, charset="unicode"))
@example("\ud7ff\ue000\U00010000")
@cover("non-empty", 50)
def test_utf8_roundtrip(s: str) -> None:
    collect("empty" if len(s) == 0 else "non-empty")
    target(len(s), "scalar-length")
    assert s.encode("utf-8").decode("utf-8") == s
```

`@given` (and `@tear_pbt.property`) strips generated parameters from `__signature__`, so `pytest` fixtures (`tmp_path`, `monkeypatch`, etc.) work alongside generated arguments.

### With `unittest`

```python
import unittest
from tear_pbt import gen, given

class TestMath(unittest.TestCase):
    @given(gen.int(-1000, 1000), gen.int(-1000, 1000))
    def test_addition_commutes(self, a: int, b: int) -> None:
        self.assertEqual(a + b, b + a)
```

### Imperative `check()` and `sample()`

```python
from tear_pbt import Property, check, gen, regenerate, sample

# Draw values directly with tpbt2_ tokens and labels
drawn = sample(gen.int(0, 100).label("n"), seed=42, count=5)
assert regenerate(gen.int(0, 100), drawn[0].token) == drawn[0].value

# Run a property and inspect the structured RunReport
def check_non_neg(x: int) -> None:
    assert x >= 0

report = check(gen.int(0, 100), check_non_neg, seed=42, max_runs=50, failure_dir="none")
assert report.status == "passed"
assert report.runs == 50
```

On failure, `PropertyFailureError` and `HealthCheckError` (both subclasses of `PropertyError(AssertionError)`) carry the structured `RunReport` on `.report` and format the canonical failure report with a pasteable replay command scoped to the failing test.

---

## Environment Variables

| Variable | Values | Effect |
|---|---|---|
| `PBT_PROFILE` | `pr` \| `nightly` \| `replay` \| custom | Overrides the profile configured in code (`pr` by default). |
| `PBT_REPLAY` | `tpbt2_<base64url>` (or `tpbt1_...`) | Runs only the decoded tape once in replay mode (one property per process). |
| `PBT_SEED` | Decimal (`42`) or `0x` hex (`0x2a`) `u64` | Pins the Phase 3 master seed (ignored under `PBT_REPLAY`). |
| `PBT_FAILURE_DIR` | Path or `none` | Overrides `.tear-failures/`; `none` disables persistence. |
| `PBT_STATS` | `1` \| `true` | Prints the `collect()` / `gen.label()` statistics table on passing runs. |
| `PBT_MAX_RUNS` | Positive decimal integer | Overrides `max_runs` over profile and code (ignored under `PBT_REPLAY`). |
| `PBT_MAX_VALUE_CHARS` | Non-negative integer (`0` = unlimited) | Caps each printed counterexample value at N Unicode scalars (default `10000`). |

---

## Known Limits

- **One example per failure origin:** the saved-failure file keeps one example per failure origin; give independent failures (such as separate backends or checks) their own `fail(..., property=...)` tags.
- **Duplicate module suffix under non-importable `unittest discover -s`:** when discovery runs against a non-importable directory containing two files with the exact same basename, test class name, and method name in nested subfolders (e.g. `tests/test_orders.py` and `tests/europe/test_orders.py`), `unittest`'s `-k '*<test_id>'` filter can match both owners. Replaying a file found only by non-importable discovery requires both `PYTHONPATH=<dir>` and the exact dotted target (e.g. `PYTHONPATH=tests PBT_REPLAY=<token> python3 -m unittest test_orders.TestOrder.test_price`).
- **`assume(...)` with `self.subTest(...)`:** call `assume(...)` before the first `with self.subTest(...)`, not inside it (because `unittest.TestCase.subTest` catches exceptions raised inside the block) and not after a skipped `subTest` (a late `assume` overrides incomplete-trial retention).
- **Sole skipped `self.subTest(...)` with outside checks:** if every reported `subTest` skips on every input, the runner reports the test as skipped even though checks outside those groups ran on every input (and still fail if broken); put the required check in its own `subTest` if you need a passing group recorded.
- **Skipped `@xfail_example`:** pinned expected failures (`@xfail_example`) should target checks guaranteed to run; skipping the only check inside an `@xfail_example` via `subTest` is reported by the core as `UnexpectedPass`.
- **`pytest` 8 without a subtest plugin:** `pytest` 8 alone does not isolate `unittest.TestCase.subTest` blocks; use standalone `unittest`, `pytest` 9+, or `pytest` 8 with `pytest-subtests`.
- **Pre-upgrade regular-file `.jsonl.lock`:** lock files use atomic lock directories; if an interrupted writer from an earlier version left behind a stale regular `.jsonl.lock` file, remove that stale file once after confirming no writer is running.

---

## Verification

```sh
# Build / verify the native tear-pbt-ffi shared library
python3 pbt/python/scripts/build_core.py --check

# Run the Python test suites (pytest and unittest)
pytest -c pbt/python/pyproject.toml pbt/python/tests
PYTHONPATH=pbt/python/src python3 -m unittest discover -s pbt/python/tests -p "test_unittest.py"

# Run the cross-language conformance suite
cargo run -q -p tear-cli -- pbt verify --runner python
```
