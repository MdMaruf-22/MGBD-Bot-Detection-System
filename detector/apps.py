from django.apps import AppConfig


class DetectorConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "detector"

    def ready(self):
        # NOTE: intentionally NOT loading the ML models here yet.
        # We'll wire this up once model_runtime.py exists (later step),
        # so `manage.py runserver` stays fast to iterate on while we
        # build twitter_client.py and the feature_*.py services first.
        pass
