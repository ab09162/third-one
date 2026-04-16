from django.urls import path
from django.views.generic import RedirectView

from . import views

app_name = "matching"

urlpatterns = [
    path("", RedirectView.as_view(pattern_name="matching:recruiter_dashboard", permanent=False)),
    path("recruiter/", views.recruiter_dashboard, name="recruiter_dashboard"),
    path("marketplace/", views.reverse_marketplace, name="reverse_marketplace"),
]
