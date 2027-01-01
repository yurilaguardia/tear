import json
import os
import time

from django.db import connection, transaction
from django.http import JsonResponse

from bookings.models import Booking, Seat


def _delay() -> None:
    delay_ms = float(os.environ.get("BOOKING_DELAY_MS", "0"))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)


def health(request):
    connection.ensure_connection()
    return JsonResponse({"ok": True})


def create_booking(request):
    if request.method != "POST":
        return JsonResponse({"error": "method not allowed"}, status=405)
    payload = json.loads(request.body)
    seat_code = payload["seat"]
    customer = payload["customer"]
    variant = os.environ.get("BOOKING_VARIANT", "fixed")

    if variant == "planted":
        if Booking.objects.filter(seat_id=seat_code).exists():
            return JsonResponse({"booked": False}, status=409)
        _delay()
        Booking.objects.create(seat_id=seat_code, customer=customer)
        return JsonResponse({"booked": True}, status=201)

    with transaction.atomic():
        seat = Seat.objects.select_for_update().get(pk=seat_code)
        if Booking.objects.filter(seat=seat).exists():
            return JsonResponse({"booked": False}, status=409)
        _delay()
        Booking.objects.create(seat=seat, customer=customer)
    return JsonResponse({"booked": True}, status=201)
