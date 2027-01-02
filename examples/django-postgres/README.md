# django-postgres

A small Django seat-booking app (`app/`) on PostgreSQL through `psycopg`, running as a separate Python process and talking to **tear's own PostgreSQL server through a wire-protocol proxy**. The app only receives `DATABASE_URL` (`trial.url`). Neither Django nor `psycopg` is patched, and tear has no Python support. Each nonempty simple `Query` gives one choice on the `db` decision stream, and an extended batch through `Sync` gives one choice if it contains `Execute`. `tear test --schedule` explores the order in which statements from two concurrent HTTP requests reach PostgreSQL, and records, shrinks, and replays that order.

The proxy owns one unmodified PostgreSQL server per host process. `setup` runs Django migrations once against a template database through an ungated URL. Each trial clones a fresh database from that template, seeds seats `A1`, `A2`, and `A3` through `trial.query`, and starts the Django server pointed at `trial.url`.

The test declares the app as a local host with `concurrency: 2`. `act` sends one `POST /bookings` request; `round` sends two at once; `observe` reads `bookings_booking` through `trial.query`, outside the choice points; `close` closes the trial before destroying the HTTP clients and stopping the Python process. At quiet `check`, the test compares the rows in PostgreSQL with the accepted HTTP 201 replies and asserts that no seat has more than one booking.

| File | What it is |
|---|---|
| `app/bookings/models.py` | `Seat` and `Booking` models |
| `app/bookings/views.py` | `GET /health` (opens the thread's database connection) and `POST /bookings` (planted check-then-insert and fixed `select_for_update()` variants) |
| `app/config/settings.py` | Django settings parsing `DATABASE_URL`, with `CONN_MAX_AGE = None` and `CommonMiddleware` |
| `app/serve.py` | Threaded WSGI server (`ThreadedWSGIServer`) on a loopback ephemeral port |
| `booking.tear.ts` | `postgresServer({ setup })`, the host (`open`, `act`, `round`, `observe`, `close`, `scheduler: (app) => app.trial.gates`), and the `booking-django-postgres` test |
| `test/booking.test.ts` | Declaration and hook checks without PostgreSQL, then real `tear test` runs when `TEAR_POSTGRES` is set |

**The planted bug.** With `BOOKING_VARIANT=planted` (`--plant-bug`), `POST /bookings` checks `Booking.objects.filter(seat_id=seat_code).exists()` and then calls `Booking.objects.create(...)` without locking the seat row. Two concurrent requests for the same seat can both run `SELECT` before either runs `INSERT`, so both return HTTP 201 and insert a row. The stored rows still match the accepted replies, so the failure is `assert(..., "no-double-booking")`. With `BOOKING_VARIANT=fixed` (`--fixed`), the view wraps the check and insert in `transaction.atomic()` and locks the seat with `Seat.objects.select_for_update().get(pk=seat_code)`. The second locking read waits on PostgreSQL; the gates release the first transaction's `INSERT` and `COMMIT`, and the second sees the booking and returns HTTP 409.

## Connection order

The proxy names connections `c1`, `c2`, and so on in startup-completion order across a trial, and tear's recorded decisions address statements by connection label.

With Django's default `CONN_MAX_AGE = 0`, every request opens a new database connection. Two concurrent requests can complete startup in either order, swapping `cN` names across replays, and deleting an earlier step during shrinking shifts the surviving step's connection numbers so recorded labels no longer match. Keeping one connection per request and opening them in a fixed order also replays identically, but shrinking still stops at 2 or 3 steps on seeds 1, 3, and 6 because deleting an earlier step renumbers the later connections.

To keep connection order fixed across steps and replays:

- `settings.py` sets `CONN_MAX_AGE = None` so each server thread keeps its PostgreSQL connection across requests, and enables `django.middleware.common.CommonMiddleware` so responses carry `Content-Length` and `ThreadedWSGIServer` keeps HTTP/1.1 connections open.
- `booking.tear.ts` creates one keep-alive HTTP client (`http.Agent` with `keepAlive: true` and `maxSockets: 1`) per actor and calls `GET /health` in actor order during `open`.
- `health` calls `connection.ensure_connection()`, binding actor 0's thread to `c1` and actor 1's thread to `c2` before the first step runs.

Every step reuses `c1` for actor 0 and `c2` for actor 1, so replays stay identical and shrinking reduces multi-step failures to one concurrent step. Each booking request is also wrapped in `app.trial.gates.trackConnection(actor.connection, ...)`, so the gates know when an actor's HTTP request is still running in Python between SQL statements.

## Requirements

- An unmodified **PostgreSQL 16 or newer** installation, with `TEAR_POSTGRES` pointing at the `postgres` binary (`initdb` beside it).
- Python 3.12 or newer and `uv`, with the app virtualenv synced:

```sh
uv sync --project examples/django-postgres/app
```

## Run it

Run these commands from the repository root with `TEAR_POSTGRES` set and `tear` on `PATH`. Without `TEAR_POSTGRES`, the hook tests still run and the server tests skip.

```sh
bun run typecheck:django-postgres
bun run test:django-postgres
```

### The planted bug, in the default order

In the default order, `c1` finishes its `SELECT` and `INSERT` before `c2` reads, so the second request for the same seat gets HTTP 409:

```sh
tear test examples/django-postgres/booking.tear.ts --plant-bug --runs 50 --jobs 1
# PASS test booking-django-postgres (examples/django-postgres/booking.tear.ts) — 50/50 passed, 0 failed (200 steps)
```

Passing in the default order only shows that this order did not hit the race.

### Under a schedule

`--schedule random` (or `pct`) interleaves statements across `c1` and `c2`. Both `SELECT` queries can run before either `INSERT`, producing two bookings for the same seat:

```sh
tear test examples/django-postgres/booking.tear.ts --plant-bug --schedule random --runs 100 --jobs 1
# FAIL test booking-django-postgres (examples/django-postgres/booking.tear.ts) — 3/4 passed, 1 failed (14 steps)
#   failed: assert:no-double-booking (assert)
#     check assertion no-double-booking failed at step 1: seat A3 has 2 bookings
#     shrunk from 2 to 1 steps in 28 trials
#   steps:
#     1. [booking({"customer":"ana","op":"book","seat":"A3"}) | booking({"customer":"ana","op":"book","seat":"A3"})]
#        reply: [{"ok":true}, {"ok":true}]
#        state: {"booked":[{"seat":"A3","customer":"ana"},{"seat":"A3","customer":"ana"}]}
#        failure: assert:no-double-booking (no-double-booking): seat A3 has 2 bookings
```

Across seeds 1 to 6, every run found the double booking, shrank to 1 concurrent step, and replayed identically with `--twice` on both unshrunk and shrunk tokens. `--schedule pct` also found and shrank the double booking to 1 step.

Replay a printed token with `--twice` to verify both replays match:

```sh
tear test examples/django-postgres/booking.tear.ts --test booking-django-postgres --plant-bug --replay tpbt1_VFBCVAEB2oQN9tTHx08BQAQGAAAAAgECAAQGAAEGZGI6YXBwAQEBAQIbYzE6IElOU0VSVCBib29raW5nc19ib29raW5nG2MyOiBTRUxFQ1QgYm9va2luZ3NfYm9va2luZ5r_Xs4 --twice --jobs 1
```

Use the token printed by your own run if it differs.

### The fixed app

`--fixed` enables `transaction.atomic()` and `select_for_update()`. PostgreSQL blocks the second locking read until the first transaction commits, and the second request returns HTTP 409:

```sh
tear test examples/django-postgres/booking.tear.ts --fixed --schedule random --runs 100 --jobs 1
# PASS test booking-django-postgres (examples/django-postgres/booking.tear.ts) — 100/100 passed, 0 failed (400 steps)
```

A passing sample checks those runs and settings; it does not prove safety for every possible schedule.

## Limits

- **Connection reuse is required for stable `cN` ids and request tracking.** The test keeps one HTTP/1.1 connection and one PostgreSQL session per actor for the trial, and tracks each actor's in-flight HTTP request against its `cN` connection (`c1` for actor 0, `c2` for actor 1). If Django encounters a database error that closes and reopens a thread's connection, the proxy assigns a new `cN` name; later recorded decisions and active-request tracking for that actor no longer match the reopened connection.
- **Pauses between statements and the quiet window.** The proxy defaults to `quietWindowMs: 50` (overridable via `QUIET_WINDOW_MS`). Because `booking.tear.ts` registers each actor's unanswered HTTP request with `trial.gates.trackConnection(actor.connection, ...)`, the gates treat a tracked connection as busy while it has neither a parked nor an in-flight statement, and wait before taking a choice or timing out another connection's lock wait. Once a connection has a statement parked at a gate or in flight (including waiting on a PostgreSQL lock), it is no longer treated as busy in Python, so real lock waits (`55P03`) and real deadlocks (`40P01`) are still detected and handled.

  Measured with `--schedule random`, `--jobs 1`, and the default `quietWindowMs: 50` (`QUIET_WINDOW_MS` unset), adding a Python pause between a request's statements via `BOOKING_DELAY_MS` keeps recorded order and avoids false lock timeouts:

  | `BOOKING_DELAY_MS` | `QUIET_WINDOW_MS` | Replaying shrunk and unshrunk (different-customer) tokens (20 `--twice` replays each) | Fixed app (`--runs 100`) |
  |---|---|---|---|
  | 100 | 50 (default) | 20/20 identical, recorded `INSERT` order kept | 100/100 pass |
  | 200 | 50 (default) | 20/20 identical, recorded `INSERT` order kept | 100/100 pass |
  | 500 | 50 (default) | 20/20 identical, recorded `INSERT` order kept | 100/100 pass |

  What still does not work without further changes:
  - **Pauses reaching `ioDeadlineMs` (5 s by default, or half of `TEAR_CALL_TIMEOUT_MS`).** A single gap between statements (or before the first statement) that lasts at least `ioDeadlineMs` is treated as a hung request and fails the step with `no-quiet`.
  - **Unbound or pooled connections.** Active-request tracking depends on knowing which `cN` connection an unanswered request uses. If an app checks out arbitrary pooled connections per query or opens untracked background connections, the gates fall back to `quietWindowMs` for any untracked connection.
- **Only database statements are scheduled.** Python execution and HTTP handling between queries run outside tear's schedule.
- **Extra processes.** Each trial runs the host process, the PostgreSQL postmaster and guard, and the Django server process. Use `--jobs 1` to keep one trial running at a time.
