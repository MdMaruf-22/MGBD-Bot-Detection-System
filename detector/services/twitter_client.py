"""
Thin client for twitterapi.io — wraps the two endpoints this project
depends on, handles cursor pagination, and normalizes errors so
callers never have to deal with raw requests exceptions or partial
JSON.
"""
import logging
import time

import requests
from django.conf import settings

logger = logging.getLogger(__name__)


# --- Custom exceptions (Section 4.4 of the plan) ---

class TwitterClientError(Exception):
    """Base class for all twitter_client errors."""


class UserNotFoundError(TwitterClientError):
    """Username doesn't exist / suspended / deleted."""


class RateLimitError(TwitterClientError):
    """twitterapi.io rate limit hit — caller should back off/retry."""


class UpstreamAPIError(TwitterClientError):
    """Any other non-2xx response from twitterapi.io."""


def _headers():
    # CONFIRM against twitterapi.io docs — some APIs use "Authorization: Bearer <key>"
    # instead of a custom header. Adjust here if your test call needs a different header.
    return {"x-api-key": settings.TWITTERAPI_IO_KEY}


def _get(path, params, timeout=15, max_retries=3):
    url = f"{settings.TWITTERAPI_IO_BASE_URL}{path}"
    backoff = 1.0

    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=_headers(), params=params, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            raise UpstreamAPIError(f"Network error calling {path}: {exc}") from exc

        if resp.status_code == 404:
            raise UserNotFoundError(f"No such user (params={params})")

        if resp.status_code == 429:
            if attempt < max_retries - 1:
                logger.warning("Rate limited on %s, retrying in %.1fs (attempt %d/%d)",
                                path, backoff, attempt + 1, max_retries)
                time.sleep(backoff)
                backoff *= 2
                continue
            raise RateLimitError("twitterapi.io rate limit hit after retries")

        if not resp.ok:
            raise UpstreamAPIError(f"{path} returned {resp.status_code}: {resp.text[:300]}")

        try:
            return resp.json()
        except ValueError as exc:
            raise UpstreamAPIError(f"Non-JSON response from {path}: {resp.text[:300]}") from exc


def get_user_info(username: str) -> dict:
    """
    GET /twitter/user/info?userName=...
    Returns the raw `data` object (profile metadata, bio, avatar URL).
    Raises UserNotFoundError / RateLimitError / UpstreamAPIError.
    """
    payload = _get("/twitter/user/info", {"userName": username})

    # CONFIRM: some twitterapi.io endpoints nest under "data", others don't.
    # Adjust this line after your first real test call.
    data = payload.get("data")
    if not data:
        raise UserNotFoundError(f"user/info returned no data for '{username}'")
    return data


def get_tweet_timeline(user_id: str, max_tweets: int = 200, page_size: int = 20) -> list[dict]:
    """
    GET /twitter/user/tweet_timeline?userId=... (cursor-paginated).
    Collects tweets most-recent-first, stopping at max_tweets or when
    has_next_page is false. Returns a flat list of raw tweet dicts.
    """
    tweets: list[dict] = []
    cursor = None

    while len(tweets) < max_tweets:
        params = {"userId": user_id}
        if cursor:
            params["cursor"] = cursor

        payload = _get("/twitter/user/tweet_timeline", params)

        # CONFIRM shape against a real response — adjust key names if needed.
        page_tweets = payload.get("data", {}).get("tweets", [])
        if not page_tweets:
            break

        tweets.extend(page_tweets)

        if not payload.get("has_next_page"):
            break
        cursor = payload.get("cursor") or payload.get("next_cursor")
        if not cursor:
            break

        time.sleep(0.2)  # small courtesy delay between paginated calls

    return tweets[:max_tweets]


def download_profile_image(url: str, timeout: int = 10) -> bytes | None:
    """
    Downloads the profile picture. Returns None on any failure so callers
    can fall back to the grey-placeholder path (Section 1.3) instead of
    crashing feature extraction.
    """
    if not url:
        return None
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    except requests.exceptions.RequestException as exc:
        logger.warning("Profile image download failed for %s: %s", url, exc)
        return None