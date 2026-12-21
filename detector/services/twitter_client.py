"""
Thin client for X profile and timeline reads — wraps the two endpoints this project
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
    """Upstream rate limit hit — caller should back off/retry."""


class UpstreamAPIError(TwitterClientError):
    """Any other non-2xx response from twitterapi.io."""


def _get(path, params, timeout=15, max_retries=3):
    if settings.TWITTER_PROVIDER == "blipbird":
        base, key = "https://api.blipbird.com", settings.BLIPBIRD_API_KEY.strip()
        if not key:
            raise UpstreamAPIError("BLIPBIRD_API_KEY is required for Blipbird")
    elif settings.TWITTER_PROVIDER == "twitterapi":
        base, key = settings.TWITTERAPI_IO_BASE_URL, settings.TWITTERAPI_IO_KEY
    else:
        raise UpstreamAPIError("Unknown TWITTER_PROVIDER")
    backoff = 1.0

    for attempt in range(max_retries):
        try:
            resp = requests.get(
                f"{base}{path}", headers={"x-api-key": key}, params=params,
                timeout=timeout, allow_redirects=False,
            )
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
            raise RateLimitError("Upstream rate limit hit after retries")

        if not 200 <= resp.status_code < 300:
            raise UpstreamAPIError(f"{path} returned {resp.status_code}: {resp.text[:300]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise UpstreamAPIError(f"Non-JSON response from {path}: {resp.text[:300]}") from exc

        if not isinstance(payload, dict):
            raise UpstreamAPIError(f"Invalid response for {path}")
        if payload.get("status") == "error":
            if (payload.get("message") or payload.get("msg")) == "user not found":
                raise UserNotFoundError("User not found")
            raise UpstreamAPIError(f"Lookup failed for {path}")
        return payload


def get_user_info(username: str) -> dict:
    """
    GET /twitter/user/info?userName=...
    Returns the raw `data` object (profile metadata, bio, avatar URL).
    Raises UserNotFoundError / RateLimitError / UpstreamAPIError.
    """
    payload = _get("/twitter/user/info", {"userName": username})

    data = payload.get("data")
    if not data:
        raise UserNotFoundError(f"user/info returned no data for '{username}'")
    if not isinstance(data, dict) or not data.get("id") or not data.get("createdAt"):
        raise UpstreamAPIError("Profile lacks an ID or creation date")
    return data


def get_tweet_timeline(user_id: str, max_tweets: int = 200, page_size: int = 20) -> list[dict]:
    """
    GET /twitter/user/tweet_timeline?userId=... (cursor-paginated).
    Collects tweets most-recent-first, stopping at max_tweets or when
    has_next_page is false. Returns a flat list of raw tweet dicts.
    """
    tweets: list[dict] = []
    cursor = None

    seen_ids = set()
    cursors = set()
    # Both prediction views request 150 tweets. Bound paid lookups even on sparse pages.
    while len(tweets) < max_tweets:
        if settings.TWITTER_PROVIDER == "blipbird" and len(cursors) >= 8:
            break
        params = {"userId": user_id}
        if cursor:
            params["cursor"] = cursor

        payload = _get("/twitter/user/tweet_timeline", params)

        page_tweets = payload.get("tweets")
        if page_tweets is None and isinstance(payload.get("data"), dict):
            page_tweets = payload["data"].get("tweets")
        if not isinstance(page_tweets, list):
            raise UpstreamAPIError("Invalid timeline page")
        for tweet in page_tweets:
            if not isinstance(tweet, dict) or not tweet.get("id"):
                raise UpstreamAPIError("Invalid timeline item")
            if tweet["id"] not in seen_ids:
                tweets.append(tweet)
                seen_ids.add(tweet["id"])

        if not page_tweets or len(tweets) >= max_tweets or not payload.get("has_next_page"):
            break
        cursor = payload.get("next_cursor") or payload.get("cursor")
        if not cursor or cursor in cursors:
            break
        cursors.add(cursor)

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