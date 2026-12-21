import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Core ---
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-change-me")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.auth",
    "django.contrib.staticfiles",
    "rest_framework",
    "detector",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
]

STATIC_URL = "/static/"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
            ],
        },
    },
]

ROOT_URLCONF = "bot_detector_api.urls"
WSGI_APPLICATION = "bot_detector_api.wsgi.application"

# --- Database: not really used yet (no models needing persistence),
# but Django requires one configured. sqlite is fine for now.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

# --- Cache (Section 4.3 of the plan: raw API responses + derived embeddings) ---
# Using Django's local-memory cache for now — zero setup, good enough for
# solo dev/testing. NOTE: this does NOT share state across processes, so
# it silently stops being a shared cache the moment you run gunicorn with
# more than 1 worker. Swap to the Redis block below once Redis is actually
# installed and running — django-redis is already in requirements.txt.
CACHES = {
    "default": {
        "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
        "LOCATION": "bot-detector-local",
    }
}

# --- To switch to Redis later, once a Redis server is running: ---
# REDIS_URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/1")
# CACHES = {
#     "default": {
#         "BACKEND": "django_redis.cache.RedisCache",
#         "LOCATION": REDIS_URL,
#         "OPTIONS": {"CLIENT_CLASS": "django_redis.client.DefaultClient"},
#     }
# }

CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", 60 * 60 * 24))  # 24h

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
}

# --- Profile and timeline lookups ---
# Opt in with TWITTER_PROVIDER=blipbird and a separate BLIPBIRD_API_KEY.
TWITTER_PROVIDER = os.environ.get("TWITTER_PROVIDER", "twitterapi")
BLIPBIRD_API_KEY = os.environ.get("BLIPBIRD_API_KEY", "")
TWITTERAPI_IO_KEY = os.environ.get("TWITTERAPI_IO_KEY", "")
TWITTERAPI_IO_BASE_URL = "https://api.twitterapi.io"

# --- Model artifacts ---
ARTIFACTS_DIR = BASE_DIR / "detector" / "artifacts"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"