from django.urls import path

from bookings import views

urlpatterns = [
    path("health", views.health),
    path("bookings", views.create_booking),
]
