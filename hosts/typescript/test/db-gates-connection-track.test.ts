import { describe, expect, test } from "bun:test";
import { DbGatesCore, type DbGatesOptions, type GatesClock } from "../src/db/gates.ts";
import type { SchedulerSettle } from "../src/index.ts";
import type { GatedConnection, LockProbe, StatementHandle } from "../src/db/types.ts";

const WINDOW = 20;
const LOCK_SETTLE = 60;
const TIMEOUT = { timeout: 30_000 };
const TURNS = 25;

function fakeClock() {
  let now = 1_000;
  let lastId = 0;
  const timers = new Map<number, { readonly at: number; readonly run: () => void }>();
  const turns = async (): Promise<void> => {
    for (let i = 0; i < TURNS; i++) await new Promise((resolve) => setImmediate(resolve));
  };
  const clock: GatesClock = {
    now: () => now,
    setTimeout: (run, ms) => {
      timers.set(++lastId, { at: now + Math.max(1, ms), run });
      return lastId;
    },
    clearTimeout: (id) => void timers.delete(id as number),
  };
  return {
    clock,
    now: () => now,
    async to(time: number): Promise<void> {
      await turns();
      while (now < time) {
        now++;
        for (const [id, timer] of [...timers]) {
          if (timer.at > now) continue;
          timers.delete(id);
          timer.run();
        }
        await turns();
      }
    },
  };
}

function deferred<T = void>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

interface Sent {
  readonly handle: StatementHandle;
  at(): number | undefined;
}

function trial(opts: DbGatesOptions = {}) {
  const clock = fakeClock();
  const gates = new DbGatesCore({ pollMs: 1, ioDeadlineMs: 1_000, weightSettleMs: 0, ...opts }, clock.clock);
  gates.begin(undefined);
  let waiting: string[] = [];
  let edges: Array<readonly [string, string]> = [];
  const interrupted: string[] = [];
  const probe: LockProbe = {
    snapshot: async () => ({ waiting: new Set(waiting), edges }),
    interrupt: async (serverId) => {
      interrupted.push(serverId);
    },
    close: () => {},
  };
  const open = (serverId: string): GatedConnection => gates.connection({ serverId: () => serverId, probe });
  const submit = (conn: GatedConnection, gated = true, sql = "SELECT * FROM k FOR UPDATE"): Sent => {
    let at: number | undefined;
    const handle = conn.submit({
      sql,
      gated,
      send: () => void (at = clock.now()),
      fail: () => {},
    });
    return { handle, at: () => at };
  };
  return {
    gates,
    clock,
    submit,
    open,
    interrupted,
    report: (next: string[], nextEdges: Array<readonly [string, string]> = []) => {
      waiting = next;
      edges = nextEdges;
    },
    a: open("a"),
    b: open("b"),
  };
}

function settling(t: ReturnType<typeof trial>) {
  const state: { outcome?: SchedulerSettle } = {};
  void t.gates.settle().then((outcome) => (state.outcome = outcome));
  return state;
}

describe("DbGates trackConnection", () => {
  test(
    "holds a choice while a tracked connection pauses between statements past quietWindowMs",
    async () => {
      // Catches: quietWindowMs fires before the paused connection submits its next statement
      const t = trial({ quietWindowMs: WINDOW });
      try {
        const reqA = deferred();
        const reqB = deferred();
        void t.gates.trackConnection(t.a.name, reqA.promise);
        void t.gates.trackConnection(t.b.name, reqB.promise);

        const a1 = t.submit(t.a, true, "SELECT 1");
        const b1 = t.submit(t.b, true, "SELECT 2");
        await t.clock.to(t.clock.now() + WINDOW);
        expect(a1.at()).toBe(t.clock.now());
        expect(b1.at()).toBeUndefined();

        a1.handle.done();
        const doneAt = t.clock.now();
        await t.clock.to(doneAt + 200);
        expect(b1.at()).toBeUndefined();

        const a2 = t.submit(t.a, true, "INSERT INTO k VALUES (1)");
        await t.clock.to(doneAt + 200 + WINDOW);
        expect(a2.at()).toBe(doneAt + 200 + WINDOW);
        expect(b1.at()).toBeUndefined();
        expect(t.gates.log().decisions.map((decision) => decision.runnable)).toEqual([
          ["1000001", "2000001"],
          ["1000002", "2000001"],
        ]);

        a2.handle.done();
        reqA.resolve();
        await t.clock.to(t.clock.now() + WINDOW);
        expect(b1.at()).toBe(t.clock.now());
        b1.handle.done();
        reqB.resolve();
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "holds off handleStuck while holder is active between statements, then releases holder's next statement",
    async () => {
      // Catches: holder pausing past quietWindowMs + lockSettleMs triggers a false interrupt on waiter
      const t = trial({ quietWindowMs: WINDOW, lockSettleMs: LOCK_SETTLE });
      try {
        const reqA = deferred();
        const reqB = deferred();
        void t.gates.trackConnection(t.a.name, reqA.promise);
        void t.gates.trackConnection(t.b.name, reqB.promise);

        const bWait = t.submit(t.b, false, "SELECT * FROM k FOR UPDATE");
        const aRead = t.submit(t.a, false, "SELECT * FROM k");
        t.report(["b"], [["b", "a"]]);
        await t.clock.to(t.clock.now() + 5);
        aRead.handle.done();

        // Connection a is now paused between statements for 300 ms (> WINDOW + LOCK_SETTLE).
        const pauseStart = t.clock.now();
        await t.clock.to(pauseStart + 300);
        expect(t.interrupted).toEqual([]);
        expect(bWait.handle.timedOut()).toBe(false);

        const aCommit = t.submit(t.a, true, "COMMIT");
        await t.clock.to(pauseStart + 300 + WINDOW);
        expect(aCommit.at()).toBe(pauseStart + 300 + WINDOW);
        expect(t.interrupted).toEqual([]);
        aCommit.handle.done();
        t.report([]);
        bWait.handle.done();
        reqA.resolve();
        reqB.resolve();
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "still times out a real lock wait when the waiter is tracked and the holder is idle",
    async () => {
      // Catches: a tracked connection waiting on a lock is mistaken for active app work and hangs
      const t = trial({ quietWindowMs: WINDOW, lockSettleMs: LOCK_SETTLE });
      try {
        const reqB = deferred();
        void t.gates.trackConnection(t.b.name, reqB.promise);

        const bLock = t.submit(t.b, true, "SELECT * FROM k FOR UPDATE");
        await t.clock.to(t.clock.now() + WINDOW);
        expect(bLock.at()).toBe(t.clock.now());
        t.report(["b"], [["b", "a"]]);

        await t.clock.to(t.clock.now() + WINDOW + LOCK_SETTLE);
        expect(t.interrupted).toEqual(["b"]);
        expect(bLock.handle.timedOut()).toBe(true);
        t.report([]);
        bLock.handle.done("55P03");
        reqB.resolve();
        await t.clock.to(t.clock.now() + WINDOW);
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "still fails as no-quiet with onStuck: fail on a real lock wait while waiter is tracked",
    async () => {
      // Catches: onStuck: fail does not report a blocked tracked connection
      const t = trial({ quietWindowMs: WINDOW, lockSettleMs: LOCK_SETTLE, onStuck: "fail" });
      try {
        const reqB = deferred();
        void t.gates.trackConnection(t.b.name, reqB.promise);

        const bLock = t.submit(t.b, true, "SELECT * FROM k FOR UPDATE");
        const settle = settling(t);
        await t.clock.to(t.clock.now() + WINDOW);
        expect(bLock.at()).toBe(t.clock.now());
        t.report(["b"], [["b", "a"]]);

        await t.clock.to(t.clock.now() + WINDOW + LOCK_SETTLE);
        expect(settle.outcome).toMatchObject({ settled: false, reason: "io" });
        expect(settle.outcome!.pendingIo[0]).toContain("waits on a lock held by c1");
        reqB.resolve();
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "still lets the server break a real deadlock when both connections are tracked",
    async () => {
      // Catches: tracked connections waiting on each other are treated as active work or timed out early
      const t = trial({ quietWindowMs: WINDOW, lockSettleMs: LOCK_SETTLE, deadlockGraceMs: 200 });
      try {
        const reqA = deferred();
        const reqB = deferred();
        void t.gates.trackConnection(t.a.name, reqA.promise);
        void t.gates.trackConnection(t.b.name, reqB.promise);

        const aLock = t.submit(t.a, false, "SELECT * FROM k FOR UPDATE");
        t.report(["a"], [["a", "b"]]);
        // Connection b pauses past quietWindowMs + lockSettleMs before closing the cycle.
        await t.clock.to(t.clock.now() + 150);
        expect(t.interrupted).toEqual([]);

        const bLock = t.submit(t.b, true, "SELECT * FROM k FOR UPDATE");
        await t.clock.to(t.clock.now() + WINDOW);
        expect(bLock.at()).toBeDefined();

        t.report(["a", "b"], [["a", "b"], ["b", "a"]]);
        await t.clock.to(t.clock.now() + 40);
        expect(t.interrupted).toEqual([]);

        t.report([]);
        bLock.handle.done("40P01");
        aLock.handle.done();
        reqA.resolve();
        reqB.resolve();
        const settle = settling(t);
        await t.clock.to(t.clock.now() + WINDOW);
        expect(settle.outcome).toMatchObject({ settled: true, reason: "idle" });
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "reports no-quiet after ioDeadlineMs when a tracked connection hangs without submitting SQL",
    async () => {
      // Catches: a hung handler holds the gates forever instead of failing at ioDeadlineMs
      const t = trial({ quietWindowMs: WINDOW, ioDeadlineMs: 120 });
      try {
        const stalls: Array<SchedulerSettle | null> = [];
        t.gates.onStall((outcome) => stalls.push(outcome));
        const hung = deferred();
        void t.gates.trackConnection(t.a.name, hung.promise, "c1: hung request");

        await t.clock.to(t.clock.now() + 119);
        expect(stalls).toEqual([]);

        await t.clock.to(t.clock.now() + 1);
        expect(stalls).toHaveLength(1);
        expect(stalls[0]).toMatchObject({ settled: false, reason: "io", pendingIo: ["c1: hung request"] });
        hung.resolve();
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );

  test(
    "stops holding the gates if a tracked connection closes before its promise settles",
    async () => {
      // Catches: a closed connection keeps holding another connection's parked statement
      const t = trial({ quietWindowMs: WINDOW });
      try {
        const reqA = deferred();
        void t.gates.trackConnection(t.a.name, reqA.promise);
        const bStmt = t.submit(t.b, true, "SELECT 1");

        await t.clock.to(t.clock.now() + 100);
        expect(bStmt.at()).toBeUndefined();

        t.a.close(new Error("connection dropped"));
        await t.clock.to(t.clock.now() + WINDOW);
        expect(bStmt.at()).toBe(t.clock.now());
        bStmt.handle.done();
        reqA.resolve();
      } finally {
        t.gates.teardown();
      }
    },
    TIMEOUT,
  );
});
