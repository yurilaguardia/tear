import { existsSync } from "node:fs";
import { Agent, request as httpRequest } from "node:http";
import { join } from "node:path";
import { postgresServer, type PostgresTrial, type PostgresTrialTarget } from "@anomaly/tear/host/db";
import { assert, choice, expect, host, test } from "@anomaly/tear/mbt";

const APP_DIR = join(import.meta.dir, "app");
const PYTHON = join(APP_DIR, ".venv", "bin", "python");
const MANAGE = join(APP_DIR, "manage.py");
const SERVE = join(APP_DIR, "serve.py");
const ACTORS = 2;

export const SEATS = ["A1", "A2", "A3"] as const;
export const CUSTOMERS = ["ana", "ben"] as const;

export interface BookSeat {
  op: "book";
  seat: string;
  customer: string;
}

export interface BookingReply {
  ok: boolean;
}

export interface BookingRecord {
  seat: string;
  customer: string;
}

type Act = { booking: BookSeat };

interface State {
  booked: BookingRecord[];
}

type ServerProcess = Bun.Subprocess<"pipe", "pipe", "pipe">;

export interface ActorClient {
  readonly port: number;
  readonly agent: Agent;
  readonly connection: string;
}

export interface BookingApp {
  readonly actors: readonly ActorClient[];
  readonly child: ServerProcess;
  readonly stderr: readonly string[];
  readonly trial: PostgresTrial;
}

function requirePython(): string {
  if (!existsSync(PYTHON)) {
    throw new Error("django-postgres: Python virtualenv missing; run uv sync --project examples/django-postgres/app");
  }
  return PYTHON;
}

function quietWindowMs(): number | undefined {
  const raw = process.env["QUIET_WINDOW_MS"];
  if (raw === undefined || raw === "") return undefined;
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0) {
    throw new Error("QUIET_WINDOW_MS must be a finite number of 0 or more, not " + raw);
  }
  return value;
}

function compareBookings(a: BookingRecord, b: BookingRecord): number {
  if (a.seat !== b.seat) return a.seat < b.seat ? -1 : 1;
  if (a.customer !== b.customer) return a.customer < b.customer ? -1 : 1;
  return 0;
}

function sortBookings(rows: readonly BookingRecord[]): BookingRecord[] {
  return [...rows].sort(compareBookings);
}

async function drain(stream: ReadableStream<Uint8Array>, chunks: string[]): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(decoder.decode(value, { stream: true }));
    }
    const tail = decoder.decode();
    if (tail !== "") chunks.push(tail);
  } catch (error) {
    chunks.push(String(error));
  } finally {
    reader.releaseLock();
  }
}

async function readPort(child: ServerProcess, stderrChunks: string[]): Promise<number> {
  const reader = child.stdout.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const result = await Promise.race([
        reader.read().then((chunk) => ({ kind: "chunk" as const, chunk })),
        child.exited.then((code) => ({ kind: "exit" as const, code })),
      ]);
      if (result.kind === "exit") {
        throw new Error("django-postgres: server exited with code " + result.code + ":\n" + stderrChunks.join(""));
      }
      if (result.chunk.done) {
        const code = await child.exited;
        throw new Error("django-postgres: server closed stdout (code " + code + "):\n" + stderrChunks.join(""));
      }
      buffer += decoder.decode(result.chunk.value, { stream: true });
      const newline = buffer.indexOf("\n");
      if (newline === -1) continue;
      const line = buffer.slice(0, newline).trim();
      const port = Number(line);
      if (!Number.isInteger(port) || port <= 0) {
        throw new Error("django-postgres: invalid port line: " + JSON.stringify(line));
      }
      reader.releaseLock();
      void drain(child.stdout, []);
      return port;
    }
  } catch (error) {
    reader.releaseLock();
    throw error;
  }
}

async function stopServer(child: ServerProcess): Promise<void> {
  if (child.exitCode === null) {
    try {
      await child.stdin.end();
    } catch (error) {
      if (child.exitCode === null) throw error;
    }
    if (child.exitCode === null) child.kill("SIGTERM");
  }
  await child.exited;
}

async function migrate({ url }: PostgresTrialTarget): Promise<void> {
  const python = requirePython();
  const proc = Bun.spawn([python, MANAGE, "migrate", "--noinput", "--verbosity", "0"], {
    cwd: APP_DIR,
    stdout: "pipe",
    stderr: "pipe",
    env: {
      ...process.env,
      DATABASE_URL: url,
      PYTHONUNBUFFERED: "1",
    },
  });
  const [code, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  if (code !== 0) {
    throw new Error("django-postgres: migrate failed with code " + code + ":\n" + stdout + stderr);
  }
}

interface HttpResponse {
  readonly status: number;
  readonly body: string;
  readonly closed: boolean;
}

function sendHttp(
  actor: ActorClient,
  method: "GET" | "POST",
  path: string,
  payload?: string,
): Promise<HttpResponse> {
  return new Promise<HttpResponse>((resolve, reject) => {
    const body = payload === undefined ? undefined : Buffer.from(payload);
    const headers: Record<string, string | number> = { connection: "keep-alive" };
    if (body !== undefined) {
      headers["content-type"] = "application/json";
      headers["content-length"] = body.length;
    }
    const req = httpRequest(
      {
        host: "127.0.0.1",
        port: actor.port,
        method,
        path,
        agent: actor.agent,
        headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer | string) => {
          chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
        });
        res.on("error", reject);
        res.on("end", () => {
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString("utf8"),
            closed: res.headers["connection"]?.toLowerCase() === "close",
          });
        });
      },
    );
    req.on("error", reject);
    if (body !== undefined) req.write(body);
    req.end();
  });
}

async function readStderr(stderr: readonly string[]): Promise<string> {
  for (let i = 0; i < 10 && stderr.length === 0; i++) {
    await new Promise<void>((resolve) => setTimeout(resolve, 5));
  }
  return stderr.join("").trim();
}

async function book(
  actor: ActorClient,
  action: BookSeat,
  stderr: readonly string[],
  gates: PostgresTrial["gates"],
): Promise<BookingReply> {
  const response = await gates.trackConnection(
    actor.connection,
    sendHttp(
      actor,
      "POST",
      "/bookings",
      JSON.stringify({ seat: action.seat, customer: action.customer }),
    ),
  );
  if (response.status !== 201 && response.status !== 409) {
    const detail = await readStderr(stderr);
    const body = response.body.trim();
    const message = detail === "" ? body : body + "\n" + detail;
    throw new Error("django-postgres: unexpected HTTP " + response.status + ": " + message);
  }
  if (response.closed) {
    throw new Error("django-postgres: server closed keep-alive connection");
  }
  return { ok: response.status === 201 };
}

const database = postgresServer({
  setup: migrate,
  gates: { pollMs: 1, ioDeadlineMs: 5_000, deadlockGraceMs: 200 },
});

export const bookingHost = host<BookingApp, BookSeat, BookingReply, BookingRecord[]>({
  async open(context) {
    const python = requirePython();
    const quiet = quietWindowMs();
    const trial = await database.trial(quiet === undefined ? {} : { gates: { quietWindowMs: quiet } });
    let child: ServerProcess | undefined;
    const actors: ActorClient[] = [];
    try {
      const values = SEATS.map((seat) => "('" + seat + "')").join(", ");
      await trial.query("INSERT INTO bookings_seat (code) VALUES " + values);
      const stderrChunks: string[] = [];
      child = Bun.spawn([python, SERVE], {
        cwd: APP_DIR,
        stdin: "pipe",
        stdout: "pipe",
        stderr: "pipe",
        env: {
          ...process.env,
          DATABASE_URL: trial.url,
          BOOKING_VARIANT: context.bug === "double-booking" ? "planted" : "fixed",
          PYTHONUNBUFFERED: "1",
        },
      });
      void drain(child.stderr, stderrChunks);
      const port = await readPort(child, stderrChunks);
      for (let i = 0; i < ACTORS; i++) {
        const actor: ActorClient = {
          port,
          agent: new Agent({ keepAlive: true, maxSockets: 1 }),
          connection: "c" + (i + 1),
        };
        actors.push(actor);
        const health = await sendHttp(actor, "GET", "/health");
        if (health.status !== 200) {
          const detail = await readStderr(stderrChunks);
          const body = health.body.trim();
          const message = detail === "" ? body : body + "\n" + detail;
          throw new Error("django-postgres: health check returned HTTP " + health.status + ": " + message);
        }
        if (health.closed) {
          throw new Error("django-postgres: health check closed keep-alive connection");
        }
      }
      return { actors, child, stderr: stderrChunks, trial };
    } catch (error) {
      try {
        await trial.close();
      } finally {
        for (const actor of actors) actor.agent.destroy();
        if (child !== undefined) await stopServer(child);
      }
      throw error;
    }
  },

  act(app, action) {
    return book(app.actors[0]!, action, app.stderr, app.trial.gates);
  },

  round(app, actions) {
    if (actions.length > app.actors.length) {
      throw new Error("django-postgres: too many concurrent bookings");
    }
    return Promise.all(actions.map((action, actor) => book(app.actors[actor]!, action, app.stderr, app.trial.gates)));
  },

  async observe(app) {
    const result = await app.trial.query("SELECT seat_id, customer FROM bookings_booking ORDER BY seat_id, customer");
    return sortBookings(
      result.rows.map((row) => ({
        seat: String(row[0] ?? ""),
        customer: String(row[1] ?? ""),
      })),
    );
  },

  async close(app) {
    try {
      await app.trial.close();
    } finally {
      for (const actor of app.actors) actor.agent.destroy();
      await stopServer(app.child);
    }
  },

  scheduler: (app) => app.trial.gates,
});

export default test<Act, State, { booking: typeof bookingHost }>({
  id: "booking-django-postgres",
  description: "concurrent Django seat bookings through the PostgreSQL proxy",
  maxSteps: 4,
  concurrency: 2,
  bug: "double-booking",
  hosts: { booking: bookingHost },
  state: () => ({ booked: [] }),
  choices() {
    return SEATS.flatMap((seat) =>
      CUSTOMERS.map((customer) => choice<Act>({ booking: { op: "book", seat, customer } })),
    );
  },
  act(world, action) {
    world.hosts.booking.send(action.booking);
  },
  reply(world, sent, reply) {
    const booking = reply as BookingReply;
    if (booking.ok) {
      world.state.booked.push({ seat: sent.action.seat, customer: sent.action.customer });
    }
  },
  check(world) {
    const stored = world.snapshots.booking;
    const expected = sortBookings(world.state.booked);
    expect(stored, "bookings").toEqual(expected);
    const counts = new Map<string, number>();
    for (const row of stored) counts.set(row.seat, (counts.get(row.seat) ?? 0) + 1);
    const doubled = [...counts.entries()].find(([, count]) => count > 1);
    assert(
      doubled === undefined,
      "no-double-booking",
      doubled === undefined ? "" : "seat " + doubled[0] + " has " + doubled[1] + " bookings",
    );
  },
});
