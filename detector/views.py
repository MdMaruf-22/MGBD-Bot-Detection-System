import hashlib
import logging

from django.conf import settings
from django.core.cache import cache
from django.views.generic import TemplateView
import json

import numpy as np
import torch
import torch.nn.functional as F
from django.http import StreamingHttpResponse

from .services import feature_bio, feature_listhash, feature_metadata, feature_neighbor, feature_timeline, feature_vision

from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework import status

from .serializers import PredictRequestSerializer, PredictResponseSerializer
from .services import model_runtime, twitter_client
from .services.twitter_client import RateLimitError, UpstreamAPIError, UserNotFoundError

logger = logging.getLogger(__name__)

# Bump this whenever any model artifact (checkpoint, scalers, class_prior)
# changes, so old cached predictions don't silently mix with new ones.
MODEL_ARTIFACT_VERSION = "v1"


def _cache_key(username: str) -> str:
    # Hash to keep the key short/safe regardless of username content.
    raw = f"predict:{MODEL_ARTIFACT_VERSION}:{username.lower()}"
    return hashlib.sha256(raw.encode()).hexdigest()


class PredictView(APIView):
    def post(self, request):
        req_serializer = PredictRequestSerializer(data=request.data)
        req_serializer.is_valid(raise_exception=True)
        username = req_serializer.validated_data["username"]

        cache_key = _cache_key(username)
        cached_result = cache.get(cache_key)
        if cached_result is not None:
            cached_result = {**cached_result, "cached": True}
            return Response(PredictResponseSerializer(cached_result).data)

        try:
            user_info = twitter_client.get_user_info(username)
            tweets = twitter_client.get_tweet_timeline(user_info["id"], max_tweets=150)
            tweet_texts = [t.get("text", "") for t in tweets]

            prediction = model_runtime.predict(user_info, tweet_texts)

        except UserNotFoundError:
            return Response(
                {"error": f"User '{username}' not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        except RateLimitError:
            return Response(
                {"error": "Upstream rate limit hit. Please try again shortly."},
                status=status.HTTP_429_TOO_MANY_REQUESTS,
            )
        except UpstreamAPIError as exc:
            logger.error("Upstream API error for username=%s: %s", username, exc)
            return Response(
                {"error": "Upstream data provider error. Please try again later."},
                status=status.HTTP_502_BAD_GATEWAY,
            )
        except Exception:
            logger.exception("Unexpected error predicting for username=%s", username)
            return Response(
                {"error": "Internal server error."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        result = {
            "username": username,
            "predicted_label": prediction["predicted_label"],
            "bot_probability": prediction["bot_probability"],
            "human_probability": prediction["human_probability"],
        }
        cache.set(cache_key, result, timeout=settings.CACHE_TTL_SECONDS)

        return Response(PredictResponseSerializer({**result, "cached": False}).data)

class IndexView(TemplateView):
    template_name = "detector/index.html"

def _sse(event_type: str, data: dict) -> str:
    payload = json.dumps({"type": event_type, **data})
    return f"data: {payload}\n\n"


def _predict_stream_generator(username: str):
    cache_key = _cache_key(username)
    cached_result = cache.get(cache_key)
    if cached_result is not None:
        yield _sse("step", {"label": "Found cached result"})
        yield _sse("done", {**cached_result, "cached": True})
        return

    try:
        yield _sse("step", {"label": "Fetching profile data"})
        user_info = twitter_client.get_user_info(username)

        yield _sse("step", {"label": "Fetching recent tweets"})
        tweets = twitter_client.get_tweet_timeline(user_info["id"], max_tweets=150)
        tweet_texts = [t.get("text", "") for t in tweets]

        yield _sse("step", {"label": "Encoding bio"})
        bio_vec = feature_bio.encode_bio(user_info.get("description"))

        yield _sse("step", {"label": "Encoding tweet history"})
        timeline_vec = feature_timeline.build_timeline_vector(tweet_texts)

        yield _sse("step", {"label": "Analyzing profile image"})
        vision_vec, has_valid_image, has_default_image = feature_vision.encode_profile_image(
            user_info.get("profilePicture")
        )

        yield _sse("step", {"label": "Computing metadata features"})
        meta_vec = feature_metadata.build_scaled_vector(user_info)
        listhash_vec = feature_listhash.build_vector()
        neighbor_vec = feature_neighbor.build_vector()

        flags_vec = np.array([
            int(bool(user_info.get("description"))),
            int(bool(tweet_texts)),
            int(bool(user_info.get("profilePicture"))),
            1,
            has_valid_image,
            has_default_image,
        ], dtype=np.float64)

        # NOTE: this assembly order (meta -> listhash -> flags -> neighbor) MUST
        # stay in sync with model_runtime.build_feature_vector(). If you change
        # one, change the other — this duplication is the cost of real
        # step-by-step progress reporting (see conversation notes).
        tabular_raw = np.concatenate([meta_vec, listhash_vec, flags_vec, neighbor_vec])
        tabular_scaled = model_runtime._get_tabular_scaler().transform(tabular_raw.reshape(1, -1)).flatten()
        vector = np.concatenate([bio_vec, timeline_vec, vision_vec, tabular_scaled]).astype(np.float32)

        yield _sse("step", {"label": "Running classifier"})
        x_dict = {"user": torch.tensor(vector, dtype=torch.float32).unsqueeze(0)}
        edge_index_dict = model_runtime._build_isolated_edge_index_dict()
        model = model_runtime._get_model()
        with torch.no_grad():
            logits, _ = model(x_dict, edge_index_dict)
            probs = F.softmax(logits, dim=1).squeeze(0)

        bot_probability = probs[model_runtime.BOT_LABEL_INDEX].item()
        predicted_label = "bot" if bot_probability >= 0.5 else "human"

        result = {
            "username": username,
            "predicted_label": predicted_label,
            "bot_probability": bot_probability,
            "human_probability": probs[1 - model_runtime.BOT_LABEL_INDEX].item(),
        }
        cache.set(cache_key, result, timeout=settings.CACHE_TTL_SECONDS)

        yield _sse("done", {**result, "cached": False})

    except UserNotFoundError:
        yield _sse("error", {"message": f"User '{username}' not found."})
    except RateLimitError:
        yield _sse("error", {"message": "Upstream rate limit hit. Please try again shortly."})
    except UpstreamAPIError as exc:
        logger.error("Upstream API error for username=%s: %s", username, exc)
        yield _sse("error", {"message": "Upstream data provider error. Please try again later."})
    except Exception:
        logger.exception("Unexpected error predicting for username=%s", username)
        yield _sse("error", {"message": "Internal server error."})


def predict_stream_view(request):
    username = (request.GET.get("username") or "").strip().lstrip("@")
    if not username or not username.replace("_", "").isalnum():
        def _err():
            yield _sse("error", {"message": "Invalid username."})
        return StreamingHttpResponse(_err(), content_type="text/event-stream")

    response = StreamingHttpResponse(
        _predict_stream_generator(username), content_type="text/event-stream"
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response