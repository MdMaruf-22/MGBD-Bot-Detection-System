"""
Section 1.1: metadata block (17 dims). Confirmed against the actual
training feature-engineering script:

  raw features -> log1p on 8 heavy-tailed continuous cols -> RobustScaler
  fit on 11 continuous features ONLY -> concat with 6 RAW (unscaled)
  binary flags, continuous block first, binary block second.

This 17-dim output is later concatenated with listhash(12) + flags(6) +
neighbor(4) into a 39-dim tabular block, which gets a SEPARATE
StandardScaler applied in model_runtime.py (fit on the full 39-dim
block, train-split only) — do not scale twice. This file only produces
the RobustScaler-stage output.

TODO (you): confirm META_ROBUST_SCALER_PATH matches your exported filename.
"""
from datetime import datetime, timezone

import joblib
import numpy as np
from django.conf import settings

# TODO (you): confirm this is the actual filename you exported the
# RobustScaler (fit on the 11 continuous features) as.
META_ROBUST_SCALER_PATH = settings.ARTIFACTS_DIR / "meta_robust_scaler.joblib"

_scaler = None


def _get_scaler():
    global _scaler
    if _scaler is None:
        _scaler = joblib.load(META_ROBUST_SCALER_PATH)
    return _scaler


# Order confirmed against the training script's LOG_TRANSFORM_FEATURES +
# NO_LOG_FEATURES concatenation.
LOG_TRANSFORM_FEATURES = [
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count",
    "follower_following_ratio",
    "tweets_per_day",
    "followers_per_day",
    "following_per_day",
]

NO_LOG_FEATURES = [
    "account_age_days",
    "username_digit_ratio",
    "name_username_len_diff",
]

CONTINUOUS_FEATURES = LOG_TRANSFORM_FEATURES + NO_LOG_FEATURES  # 11, in this exact order

# Confirmed raw (never scaled), in this exact order — appended AFTER
# the RobustScaler-transformed continuous block.
BINARY_FEATURES = [
    "verified",
    "protected",
    "has_location",
    "has_pinned_tweet",
    "bio_has_url",
    "has_external_url",
]


# NOTE: user/info returns ISO8601 (confirmed against live data). The
# tweet_timeline endpoint's nested author.createdAt uses a DIFFERENT format
# ("Tue Jun 02 20:12:29 +0000 2009") — don't confuse the two if this file
# is ever extended to parse dates from timeline data.
def _parse_twitter_date(date_str: str) -> datetime:
    # user/info returns ISO8601 with microseconds, e.g. "2009-06-02T20:12:29.000000Z"
    # The trailing "Z" is matched literally by %fZ, not parsed as tzinfo, so
    # strptime returns a naive datetime — attach UTC explicitly or the later
    # subtraction against an aware `now` will raise.
    dt = datetime.strptime(date_str, "%Y-%m-%dT%H:%M:%S.%fZ")
    return dt.replace(tzinfo=timezone.utc)


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(1 for c in text if c.isdigit())
    return digits / (len(text) + 1)  # training uses len+1 in the denominator — matched here


def extract_raw_features(user_info: dict) -> dict:
    """
    Builds the 17 raw (pre-transform) metadata features from a user/info
    response dict. Field mapping per Section 1.1 + confirmed training script.
    """
    followers = user_info.get("followers", 0) or 0
    following = user_info.get("following", 0) or 0
    tweet_count = user_info.get("statusesCount", 0) or 0
    username = user_info.get("userName", "") or ""
    name = user_info.get("name", "") or ""
    description = (user_info.get("description") or "").lower()
    created_at_raw = user_info.get("createdAt")

    now = datetime.now(timezone.utc)
    created_at = _parse_twitter_date(created_at_raw)
    account_age_days = max((now - created_at).days, 0)

    return {
        "followers_count": followers,
        "following_count": following,
        "tweet_count": tweet_count,
        "listed_count": 0,  # NOT AVAILABLE via twitterapi.io — Section 1.1
        "follower_following_ratio": followers / (following + 1),
        "tweets_per_day": tweet_count / (account_age_days + 1),
        "followers_per_day": followers / (account_age_days + 1),
        "following_per_day": following / (account_age_days + 1),
        "account_age_days": account_age_days,
        "username_digit_ratio": _digit_ratio(username),
        "name_username_len_diff": abs(len(name) - len(username)),
        "verified": int(bool(user_info.get("isBlueVerified"))),
        "protected": int(bool(user_info.get("protected"))),
        "has_location": int(bool(user_info.get("location"))),
        "has_pinned_tweet": int(bool(user_info.get("pinnedTweetIds"))),
        "bio_has_url": int("http" in description),
        "has_external_url": int(bool(user_info.get("url"))),
    }


def build_scaled_vector(user_info: dict) -> np.ndarray:
    """
    Full 17-dim pipeline: raw -> log1p (8 cols) -> RobustScaler
    (11 continuous cols only) -> concat with 6 raw binary flags.
    Output order: continuous(11) then binary(6), matching training exactly.
    """
    raw = extract_raw_features(user_info)

    continuous_row = []
    for col in CONTINUOUS_FEATURES:
        val = raw[col]
        if col in LOG_TRANSFORM_FEATURES:
            val = np.log1p(val)
        continuous_row.append(val)

    continuous_vec = np.array(continuous_row, dtype=np.float64).reshape(1, -1)
    scaler = _get_scaler()
    scaled_continuous = scaler.transform(continuous_vec).flatten()

    binary_vec = np.array([raw[col] for col in BINARY_FEATURES], dtype=np.float64)

    return np.concatenate([scaled_continuous, binary_vec])