from django.urls import include, path

from detector.views import IndexView

urlpatterns = [
    path("", IndexView.as_view(), name="index"),
    path("api/", include("detector.urls")),
]