# Async Inventory Reservations Example (`reservations-py`)

A standalone Python `asyncio` example for `tear_host` demonstrating a concurrent
check-then-act race, shrinking, and deterministic replay.

## The Service

`service.py` implements `ReservationService` over an `AsyncInventoryStore` whose
async reads and writes yield via `await asyncio.sleep(0)` to model storage hops:

- `restock(qty)` adds stock and returns `{"kind": "restocked", "stock": ...}`.
- `reserve(qty)` checks `qty <= available`, deducts stock, assigns a sequential
  reservation ID (`res-1`, `res-2`, ...), and returns `{"kind": "reserved", ...}`
  or `{"kind": "insufficient", "available": ...}`.
- `cancel(reservation_id)` releases an active reservation back to stock and
  returns `{"kind": "cancelled", ...}` or `{"kind": "not_found", "id": ...}`.
- `snapshot()` returns `{"stock": ..., "reserved": ..., "active": ...}`.

### Planted Bug (`check-then-act`)

- **Fixed (`--fixed`):** `restock`, `reserve`, and `cancel` hold an
  `asyncio.Lock` across their `get_stock()` / `set_stock()` awaits so concurrent
  operations serialize cleanly.
- **Buggy (`--plant-bug`):** `reserve` omits the lock across the `await`
  boundary. Two concurrent `reserve` tasks read the same `available` stock, both
  pass `qty <= available`, and both write `available - qty`, losing a deduction
  and overselling stock.

`reservations_host.py` wraps `ReservationService` as a `tear_host` `Test` with
`concurrency=2` and `async_round`, checking at quiet that `stock >= 0`,
`stock + sum(active.values()) == total_restocked` (`stock-conserved`), and
active reservations match the oracle (`active-agrees`).

## Running

With `tear` and `tear-host` available (or `PYTHONPATH=hosts/python/src` from a
repository checkout):

```sh
# Clean implementation passes
tear test --host "python3 examples/reservations-py/reservations_host.py" --fixed --runs 30

# Planted bug fails, shrinks to a minimal counterexample, and prints a tpbt1_ replay token
tear test --host "python3 examples/reservations-py/reservations_host.py" --plant-bug --runs 50

# Replay the printed token twice to confirm 100% deterministic reproduction
tear test --host "python3 examples/reservations-py/reservations_host.py" --plant-bug --replay tpbt1_... --twice

# Run the example's pytest suite
pytest -v examples/reservations-py/test_reservations.py
```

## Files

| File | What it is |
|---|---|
| `service.py` | Typed `asyncio` `ReservationService` and `AsyncInventoryStore` |
| `reservations_host.py` | `tear_host` `Host` and `Test` entrypoint (`serve_tests`) |
| `test_reservations.py` | `pytest` suite (in-process protocol test + `tear` CLI checks) |
