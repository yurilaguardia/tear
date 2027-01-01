import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { isLocalHost, type Sent } from "@anomaly/tear/mbt";
import bookingTest, { type BookingRecord } from "../booking.tear.ts";

const ROOT = join(import.meta.dir, "..");
const FILE = "booking.tear.ts";
const POSTGRES = process.env["TEAR_POSTGRES"];

type BookingWorld = Parameters<typeof bookingTest.choices>[0] & {
  collect: Parameters<NonNullable<typeof bookingTest.check>>[0]["collect"];
};
type State = BookingWorld["state"];

const sent = <A>(action: A): Sent<A> => ({ id: "booking#1", step: 1, host: "booking", action });
const noEnv = { hold() {}, release() {}, advance() {}, cut() {}, restart() {}, evict() {} };

const world = (state: State, stored: BookingRecord[]): BookingWorld => ({
  state,
  step: 1,
  seed: 1n,
  nowNs: 0n,
  snapshots: { booking: stored },
  apps: {} as BookingWorld["apps"],
  calls: [],
  events: [],
  hosts: { booking: { send: (action) => sent(action) } },
  services: {},
  env: noEnv,
  emit() {},
  collect() {},
});

function failureName(run: () => void): string | undefined {
  try {
    run();
    return undefined;
  } catch (err) {
    return (err as { failure?: { name?: string } }).failure?.name;
  }
}

describe("the declared test", () => {
  test("booking.tear.ts drives one proxied Django app with two concurrent requests a step", () => {
    expect(bookingTest.kind).toBe("tear-test");
    expect(bookingTest.id).toBe("booking-django-postgres");
    expect(bookingTest.bug).toBe("double-booking");
    expect(bookingTest.maxSteps).toBe(4);
    expect(bookingTest.concurrency).toBe(2);
    expect(bookingTest.state!()).toEqual({ booked: [] });
    expect(Object.keys(bookingTest.hosts)).toEqual(["booking"]);
    expect(isLocalHost(bookingTest.hosts.booking)).toBe(true);
  });

  test("a step offers every seat and customer pair", () => {
    const pairs = bookingTest
      .choices(world({ booked: [] }, []))
      .map((candidate) =>
        "action" in candidate ? candidate.action.booking.seat + ":" + candidate.action.booking.customer : "",
      );
    expect(pairs).toEqual(["A1:ana", "A1:ben", "A2:ana", "A2:ben", "A3:ana", "A3:ben"]);
  });
});

describe("the test's reply hook", () => {
  test("only an accepted booking is recorded in state", () => {
    const current = world({ booked: [] }, []);
    bookingTest.reply!(current, sent({ op: "book", seat: "A1", customer: "ana" }), { ok: true });
    expect(current.state.booked).toEqual([{ seat: "A1", customer: "ana" }]);
    bookingTest.reply!(current, sent({ op: "book", seat: "A1", customer: "ben" }), { ok: false });
    expect(current.state.booked).toEqual([{ seat: "A1", customer: "ana" }]);
  });
});

describe("the test's check compares stored bookings with accepted replies", () => {
  test("unique bookings matching 201 replies pass both assertions", () => {
    expect(failureName(() => bookingTest.check!(world({ booked: [] }, [])))).toBeUndefined();
    expect(
      failureName(() =>
        bookingTest.check!(
          world(
            { booked: [{ seat: "A2", customer: "ben" }, { seat: "A1", customer: "ana" }] },
            [{ seat: "A1", customer: "ana" }, { seat: "A2", customer: "ben" }],
          ),
        ),
      ),
    ).toBeUndefined();
  });

  test("two bookings for the same seat fail as no-double-booking", () => {
    const doubled: BookingRecord[] = [
      { seat: "A1", customer: "ana" },
      { seat: "A1", customer: "ben" },
    ];
    expect(failureName(() => bookingTest.check!(world({ booked: doubled }, doubled)))).toBe("no-double-booking");
  });

  test("a mismatch between stored rows and 201 replies fails", () => {
    expect(
      failureName(() => bookingTest.check!(world({ booked: [{ seat: "A1", customer: "ana" }] }, []))),
    ).toBe("bookings");
  });
});

function usable(bin: string): boolean {
  try {
    const result = Bun.spawnSync([bin, "test", "--help"], { stdout: "pipe", stderr: "pipe" });
    return result.exitCode === 0 && result.stdout.toString().includes("*.tear.ts");
  } catch {
    return false;
  }
}

function findTear(): string | null {
  const env = process.env["TEAR_BIN"];
  if (env !== undefined && env !== "") {
    if (!existsSync(env)) throw new Error("TEAR_BIN is " + env + ", which doesn't exist");
    return usable(env) ? env : null;
  }
  const candidates = ["target/release", "target/debug"]
    .map((dir) => join(ROOT, "..", "..", dir, "tear"))
    .filter((path) => existsSync(path));
  const onPath = Bun.which("tear");
  if (onPath !== null) candidates.push(onPath);
  return candidates.find(usable) ?? null;
}

const TEAR = findTear();

interface Failure {
  kind: { kind: string; name?: string; phase?: string };
  origin?: { operator: string };
  replayToken: string;
  unshrunkSteps?: number;
  steps: Array<{ step: unknown }>;
}
interface Report {
  status: string;
  passed?: number;
  failure?: Failure | null;
  reproducedFailure?: boolean;
  identical?: boolean | null;
}

function tear(args: string[]): Report {
  const result = Bun.spawnSync([TEAR!, "test", FILE, ...args, "--jobs", "1", "--json"], {
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
  });
  const output = result.stdout.toString();
  try {
    return JSON.parse(output) as Report;
  } catch {
    throw new Error("tear test " + FILE + " " + args.join(" ") + " printed no report:\n" + output + "\n" + result.stderr.toString());
  }
}

describe.skipIf(TEAR === null || POSTGRES === undefined)(
  `booking.tear.ts under the real tear test${POSTGRES === undefined ? " (skipped: TEAR_POSTGRES is not set)" : ""}`,
  () => {
    test("the double booking is found under a schedule, shrinks to one round, and replays twice", () => {
      const found = tear(["--plant-bug", "--schedule", "random", "--runs", "100"]);
      expect(found.status).toBe("fail");
      expect(found.passed).toBeGreaterThanOrEqual(0);
      expect(found.passed).toBeLessThan(100);
      const failure = found.failure!;
      expect(failure.kind.kind).toBe("assert");
      expect(failure.kind.name).toBe("no-double-booking");
      expect(failure.kind.phase).toBe("check");
      expect(failure.origin?.operator).toBe("assert:no-double-booking");
      expect(failure.steps).toHaveLength(1);
      const round = (failure.steps[0]!.step as { round: Array<{ booking: { seat: string } }> }).round;
      expect(round).toHaveLength(2);
      expect(round[0]!.booking.seat).toBe(round[1]!.booking.seat);
      const twice = tear(["--plant-bug", "--replay", failure.replayToken, "--twice"]);
      expect(twice.status).toBe("fail");
      expect(twice.reproducedFailure).toBe(true);
      expect(twice.identical).toBe(true);
    }, 300_000);

    test("a failing trace with two different customers replays identically", () => {
      const found = tear(["--plant-bug", "--schedule", "random", "--runs", "100", "--seed", "1", "--no-shrink"]);
      expect(found.status).toBe("fail");
      const failure = found.failure!;
      const last = failure.steps.at(-1)?.step as {
        round?: Array<{ booking: { seat: string; customer: string } }>;
      };
      const round = last.round!;
      expect(round).toHaveLength(2);
      expect(round[0]!.booking.seat).toBe(round[1]!.booking.seat);
      expect(round[0]!.booking.customer).not.toBe(round[1]!.booking.customer);
      const twice = tear(["--plant-bug", "--replay", failure.replayToken, "--twice"]);
      expect(twice.status).toBe("fail");
      expect(twice.reproducedFailure).toBe(true);
      expect(twice.identical).toBe(true);
    }, 300_000);

    test("the fixed app passes the random schedule", () => {
      const fixed = tear(["--fixed", "--schedule", "random", "--runs", "100"]);
      expect(fixed.status).toBe("pass");
      expect(fixed.passed).toBe(100);
      expect(fixed.failure).toBeNull();
    }, 300_000);
  },
);
