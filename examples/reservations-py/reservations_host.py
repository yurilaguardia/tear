"""tear model-based test host for the async inventory reservation service."""

from __future__ import annotations

from typing import Any, TypeGuard

from service import ReservationService, ServiceReply, ServiceSnapshot

from tear_host import (
    Choice,
    Host,
    HostCtx,
    JsonValue,
    Sent,
    Test,
    TestInfo,
    World,
    assert_that,
    async_round,
    expect_eq,
    g,
    serve_tests,
)


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


class ReservationsHost(
    Host[ReservationService, dict[str, Any], ServiceReply, ServiceSnapshot]
):
    """Local tear host running `ReservationService` on the trial's asyncio loop."""

    async def open(self, ctx: HostCtx) -> ReservationService:
        return ReservationService(bug=ctx.bug)

    async def act(
        self, app: ReservationService, action: dict[str, Any], ctx: HostCtx
    ) -> ServiceReply:
        kind = action.get("kind")
        if kind == "restock":
            return await app.restock(int(action["qty"]))
        if kind == "reserve":
            return await app.reserve(int(action["qty"]))
        if kind == "cancel":
            return await app.cancel(str(action["id"]))
        raise ValueError(f"unknown action kind: {kind!r}")

    async def round(
        self,
        app: ReservationService,
        actions: list[dict[str, Any]],
        ctx: HostCtx,
    ) -> list[ServiceReply]:
        return await async_round(
            app, actions, lambda svc, act: self.act(svc, act, ctx)
        )

    def observe(self, app: ReservationService, ctx: HostCtx) -> ServiceSnapshot:
        return app.snapshot()


class ReservationsTest(Test[dict[str, Any], dict[str, Any]]):
    """Stateful concurrent test verifying inventory conservation under asyncio races."""

    def info(self) -> TestInfo:
        return TestInfo(
            id="reservations",
            hosts=["service"],
            description="Async inventory reservation service with a check-then-act race",
            max_steps=20,
            bug="check-then-act",
            concurrency=2,
        )

    def hosts(self) -> dict[str, Host[Any, Any, Any, Any]]:
        return {"service": ReservationsHost()}

    def state(self) -> dict[str, Any]:
        return {"total_restocked": 0, "active": {}}

    def choices(self, w: World[dict[str, Any]]) -> list[Choice[dict[str, Any]]]:
        service: ReservationService = w.app("service")
        offered: list[Choice[dict[str, Any]]] = [
            Choice.generated(
                "restock",
                g.object({"kind": g.const("restock"), "qty": g.int(1, 5)}),
            ),
            Choice.generated(
                "reserve",
                g.object({"kind": g.const("reserve"), "qty": g.int(1, 5)}),
            ),
        ]
        if service.stock > 0:
            offered.append(Choice.exact({"kind": "reserve", "qty": service.stock}))
        for reservation_id in sorted(service.active_reservations):
            offered.append(Choice.exact({"kind": "cancel", "id": reservation_id}))
        return offered

    def act(self, w: World[dict[str, Any]], action: dict[str, Any]) -> None:
        w.send("service", action)

    def reply(self, w: World[dict[str, Any]], sent: Sent, reply: JsonValue) -> None:
        assert_that(isinstance(sent.action, dict), "action-shape", "action must be an object")
        assert_that(isinstance(reply, dict), "reply-shape", "reply must be an object")
        assert isinstance(sent.action, dict)
        assert isinstance(reply, dict)

        action_kind = sent.action.get("kind")
        reply_kind = reply.get("kind")
        active: dict[str, int] = w.state["active"]

        if action_kind == "restock":
            expect_eq("restock-reply-kind", reply_kind, "restocked")
            stock = reply.get("stock")
            assert_that(_is_int(stock) and stock >= 0, "restock-stock", f"bad stock: {stock!r}")
            qty = sent.action["qty"]
            assert isinstance(qty, int) and not isinstance(qty, bool)
            w.state["total_restocked"] = int(w.state["total_restocked"]) + qty
            return

        if action_kind == "reserve":
            qty = sent.action["qty"]
            assert isinstance(qty, int) and not isinstance(qty, bool)
            if reply_kind == "reserved":
                res_id = reply.get("id")
                assert_that(
                    isinstance(res_id, str) and bool(res_id),
                    "reserved-id",
                    f"bad reservation id: {res_id!r}",
                )
                assert isinstance(res_id, str)
                expect_eq("reserved-qty", reply.get("qty"), qty)
                stock = reply.get("stock")
                assert_that(_is_int(stock), "reserved-stock", f"bad stock: {stock!r}")
                assert_that(
                    res_id not in active,
                    "unique-reservation-id",
                    f"duplicate reservation id {res_id!r}",
                )
                active[res_id] = qty
                return
            if reply_kind == "insufficient":
                available = reply.get("available")
                assert_that(
                    _is_int(available) and available < qty,
                    "insufficient-available",
                    f"expected available < {qty}, got {available!r}",
                )
                return
            assert_that(
                False,
                "reserve-reply-kind",
                f"unexpected reserve reply kind: {reply_kind!r}",
            )
            return

        if action_kind == "cancel":
            target_id = sent.action["id"]
            assert isinstance(target_id, str)
            if reply_kind == "cancelled":
                expect_eq("cancel-reply-id", reply.get("id"), target_id)
                stock = reply.get("stock")
                assert_that(_is_int(stock), "cancel-stock", f"bad stock: {stock!r}")
                assert_that(
                    target_id in active,
                    "cancel-known-id",
                    f"cancelled unknown reservation {target_id!r}",
                )
                del active[target_id]
                return
            if reply_kind == "not_found":
                expect_eq("not-found-reply-id", reply.get("id"), target_id)
                return
            assert_that(
                False,
                "cancel-reply-kind",
                f"unexpected cancel reply kind: {reply_kind!r}",
            )
            return

        assert_that(False, "unknown-action", f"unexpected action kind: {action_kind!r}")

    def check(self, w: World[dict[str, Any]]) -> None:
        service: ReservationService = w.app("service")
        snap = service.snapshot()
        stock = snap["stock"]
        active = snap["active"]
        expected_active: dict[str, int] = w.state["active"]
        total_restocked = int(w.state["total_restocked"])

        assert_that(
            stock >= 0,
            "non-negative-stock",
            f"stock went negative: {stock}",
        )
        expect_eq(
            "stock-conserved",
            stock + sum(active.values()),
            total_restocked,
            (
                f"stock ({stock}) + reserved ({sum(active.values())}) "
                f"!= total_restocked ({total_restocked})"
            ),
        )
        expect_eq(
            "active-agrees",
            active,
            expected_active,
            "active reservations disagree with oracle",
        )


if __name__ == "__main__":
    serve_tests(ReservationsTest())
