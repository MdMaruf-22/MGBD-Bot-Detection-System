from django.urls import path

from .views import PredictView, predict_stream_view

urlpatterns = [
    path("predict/", PredictView.as_view(), name="predict"),
    path("predict-stream/", predict_stream_view, name="predict-stream"),
]