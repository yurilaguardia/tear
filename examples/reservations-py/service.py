"""Async inventory reservation service with an optional check-then-act race bug."""

from __future__ import annotations

import asyncio
from typing import Literal, TypedDict


class RestockedReply(TypedDict):
    kind: Literal["restocked"]
    stock: int


class ReservedReply(TypedDict):
    kind: Literal["reserved"]
    id: str
    qty: int
    stock: int


class InsufficientReply(TypedDict):
    kind: Literal["insufficient"]
    available: int


class CancelledReply(TypedDict):
    kind: Literal["cancelled"]
    id: str
    stock: int


class NotFoundReply(TypedDict):
    kind: Literal["not_found"]
    id: str


ServiceReply = (
    RestockedReply
    | ReservedReply
    | InsufficientReply
    | CancelledReply
    | NotFoundReply
)


class ServiceSnapshot(TypedDict):
    stock: int
    reserved: int
    active: dict[str, int]


class AsyncInventoryStore:
    """In-memory async store modeling storage hops via cooperative asyncio yields."""

    def __init__(self, initial_stock: int = 0) -> None:
        self._stock: int = initial_stock
        self._reservations: dict[str, int] = {}
        self._next_id: int = 1

    async def get_stock(self) -> int:
        await asyncio.sleep(0)
        return self._stock

    async def set_stock(self, stock: int) -> None:
        await asyncio.sleep(0)
        self._stock = stock

    async def create_reservation(self, qty: int) -> str:
        await asyncio.sleep(0)
        reservation_id = f"res-{self._next_id}"
        self._next_id += 1
        self._reservations[reservation_id] = qty
        return reservation_id

    async def delete_reservation(self, reservation_id: str) -> int | None:
        await asyncio.sleep(0)
        return self._reservations.pop(reservation_id, None)

    @property
    def stock(self) -> int:
        return self._stock

    @property
    def active_reservations(self) -> dict[str, int]:
        return dict(self._reservations)


class ReservationService:
    """Inventory reservation service built over an async storage layer.

    When `bug == "check-then-act"`, `reserve` omits the `asyncio.Lock` around its
    check-then-act sequence across `await` boundaries, allowing concurrent
    reservations to read the same available stock and oversell.
    """

    def __init__(
        self,
        *,
        bug: str | None = None,
        store: AsyncInventoryStore | None = None,
    ) -> None:
        self.bug: str | None = bug
        self._store: AsyncInventoryStore = (
            store if store is not None else AsyncInventoryStore()
        )
        self._lock: asyncio.Lock = asyncio.Lock()

    async def restock(self, qty: int) -> RestockedReply:
        if qty <= 0:
            raise ValueError(f"restock qty must be positive, got {qty}")
        async with self._lock:
            current = await self._store.get_stock()
            new_stock = current + qty
            await self._store.set_stock(new_stock)
            return {"kind": "restocked", "stock": new_stock}

    async def _reserve_unlocked(self, qty: int) -> ReservedReply | InsufficientReply:
        available = await self._store.get_stock()
        if qty > available:
            return {"kind": "insufficient", "available": available}
        new_stock = available - qty
        await self._store.set_stock(new_stock)
        reservation_id = await self._store.create_reservation(qty)
        return {
            "kind": "reserved",
            "id": reservation_id,
            "qty": qty,
            "stock": new_stock,
        }

    async def reserve(self, qty: int) -> ReservedReply | InsufficientReply:
        if qty <= 0:
            raise ValueError(f"reserve qty must be positive, got {qty}")
        if self.bug == "check-then-act":
            return await self._reserve_unlocked(qty)
        async with self._lock:
            return await self._reserve_unlocked(qty)

    async def cancel(self, reservation_id: str) -> CancelledReply | NotFoundReply:
        async with self._lock:
            qty = await self._store.delete_reservation(reservation_id)
            if qty is None:
                return {"kind": "not_found", "id": reservation_id}
            current = await self._store.get_stock()
            new_stock = current + qty
            await self._store.set_stock(new_stock)
            return {"kind": "cancelled", "id": reservation_id, "stock": new_stock}

    @property
    def stock(self) -> int:
        return self._store.stock

    @property
    def active_reservations(self) -> dict[str, int]:
        return self._store.active_reservations

    def snapshot(self) -> ServiceSnapshot:
        active = self._store.active_reservations
        return {
            "stock": self._store.stock,
            "reserved": sum(active.values()),
            "active": active,
        }
