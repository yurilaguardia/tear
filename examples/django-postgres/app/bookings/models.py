from django.db import models


class Seat(models.Model):
    code = models.CharField(max_length=16, primary_key=True)


class Booking(models.Model):
    seat = models.ForeignKey(Seat, on_delete=models.CASCADE, related_name="bookings")
    customer = models.CharField(max_length=64)
