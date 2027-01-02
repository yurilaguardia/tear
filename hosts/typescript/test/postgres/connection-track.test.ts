import { afterAll, afterEach, beforeAll, describe, expect, test } from "bun:test";
import { Client } from "pg";
import { postgresServer, type PostgresHost, type PostgresTrialTarget } from "../../src/db/index.ts";

const describePostgres = process.env["TEAR_POSTGRES"] ? describe : describe.skip;

async function connect(url: string): Promise<Client> {
  const client = new Client({ connectionString: url, connectionTimeoutMillis: 2_000, query_timeout: 5_000 });
  client.on("error", () => {});
  await client.connect();
  return client;
}

async function migrate({ url }: PostgresTrialTarget): Promise<void> {
  const setup = await connect(url);
  try {
    await setup.query("CREATE TABLE seats (code text PRIMARY KEY, held boolean NOT NULL DEFAULT false)");
    await setup.query("INSERT INTO seats (code) VALUES ('A1'), ('A2')");
  } finally {
    await setup.end();
  }
}

async function outcome(query: Promise<unknown>): Promise<"ok" | string> {
  return query.then(
    () => "ok",
    (error: { code?: string; message?: string }) => error.code ?? error.message ?? "unknown",
  );
}

describePostgres("DbGates.trackConnection with PostgreSQL (requires TEAR_POSTGRES)", () => {
  let host: PostgresHost;
  const clients: Client[] = [];

  async function open(url: string): Promise<Client> {
    const client = await connect(url);
    clients.push(client);
    return client;
  }

  async function endClients(): Promise<void> {
    await Promise.all(clients.splice(0).map((client) => client.end().catch(() => {})));
  }

  beforeAll(() => {
    host = postgresServer({ setup: migrate, gates: { pollMs: 1, ioDeadlineMs: 5_000, deadlockGraceMs: 200 } });
  });

  afterEach(async () => {
    await endClients();
  });

  afterAll(async () => {
    await host?.close();
  }, 30_000);

  test(
    "does not falsely time out a waiter when the lock holder pauses past quietWindowMs and lockSettleMs",
    async () => {
      // Catches: pause > quietWindowMs + lockSettleMs while holding a row lock causes a false 55P03
      const trial = await host.trial();
      await trial.query("SELECT 1");
      const c1 = await open(trial.url);
      const c2 = await open(trial.url);

      await c2.query("BEGIN");
      await c2.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE");
      await c1.query("BEGIN");

      // Default order releases c1's locking read before c2's SELECT 1, so c1 blocks on c2's lock
      // before c2 enters its 250 ms pause.
      const waiter = trial.gates.trackConnection("c1", (async () => {
        const lock = await outcome(c1.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE"));
        if (lock === "ok") await c1.query("COMMIT");
        return lock;
      })());

      const holder = trial.gates.trackConnection("c2", (async () => {
        await c2.query("SELECT 1");
        await Bun.sleep(250);
        await c2.query("UPDATE seats SET held = true WHERE code = 'A1'");
        await c2.query("COMMIT");
      })());

      const [waiterResult] = await Promise.all([waiter, holder]);
      expect(waiterResult).toBe("ok");
      expect(trial.gates.takeEvents().some((event) => event.name === "db.timeout")).toBe(false);
    },
    30_000,
  );

  test(
    "still times out a real lock wait with SQLSTATE 55P03 when the holder is idle",
    async () => {
      // Catches: tracking the waiting connection hides a real lock wait from handleStuck
      const trial = await host.trial();
      await trial.query("SELECT 1");
      const c1 = await open(trial.url);
      const c2 = await open(trial.url);

      // c1 finishes its request while leaking an open transaction that holds the lock.
      await trial.gates.trackConnection("c1", (async () => {
        await c1.query("BEGIN");
        await c1.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE");
      })());

      const result = await trial.gates.trackConnection("c2", (async () => {
        await c2.query("BEGIN");
        return outcome(c2.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE"));
      })());

      expect(result).toBe("55P03");
      expect(trial.gates.takeEvents().some((event) => event.name === "db.timeout")).toBe(true);
    },
    30_000,
  );

  test(
    "still fails as no-quiet with onStuck: fail on a real lock wait when the holder is idle",
    async () => {
      // Catches: tracking the waiting connection hides a real lock wait from onStuck: fail
      const trial = await host.trial({ gates: { onStuck: "fail" } });
      await trial.query("SELECT 1");
      const c1 = await open(trial.url);
      const c2 = await open(trial.url);

      await trial.gates.trackConnection("c1", (async () => {
        await c1.query("BEGIN");
        await c1.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE");
      })());

      await c2.query("BEGIN");
      const started = performance.now();
      const waiter = trial.gates.trackConnection(
        "c2",
        outcome(c2.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE")),
      );
      const settled = await trial.gates.settle();
      expect(performance.now() - started).toBeLessThan(2_000);
      expect(settled.settled).toBe(false);
      expect(settled.reason).toBe("io");
      expect(settled.pendingIo[0]).toContain("waits on a lock held by c1");
      await trial.abort();
      await waiter;
    },
    30_000,
  );

  test(
    "still detects a real deadlock with SQLSTATE 40P01 even when the closer pauses first",
    async () => {
      // Catches: tracked connections break deadlock detection or turn 40P01 into a false 55P03
      const trial = await host.trial();
      await trial.query("SELECT 1");
      const c1 = await open(trial.url);
      const c2 = await open(trial.url);

      await c1.query("BEGIN");
      await c1.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE");
      await c2.query("BEGIN");
      await c2.query("SELECT code FROM seats WHERE code = 'A2' FOR UPDATE");

      // Default order releases c1's locking read first so c1 waits on c2, then c2 runs SELECT 1
      // and pauses 200 ms before closing the deadlock cycle.
      const first = trial.gates.trackConnection("c1", outcome(c1.query("SELECT code FROM seats WHERE code = 'A2' FOR UPDATE")));
      const second = trial.gates.trackConnection("c2", (async () => {
        await c2.query("SELECT 1");
        await Bun.sleep(200);
        return outcome(c2.query("SELECT code FROM seats WHERE code = 'A1' FOR UPDATE"));
      })());

      const [r1, r2] = await Promise.all([first, second]);
      expect({ r1, r2 }).toEqual({ r1: "ok", r2: "40P01" });
      expect(trial.gates.takeEvents().some((event) => event.name === "db.timeout")).toBe(false);
    },
    30_000,
  );
});
