"""
Section 1.5: list/hashtag block. No twitterapi.io endpoint exposes this
data for live users, so it's always zero-filled — this is a legitimate
"no activity observed" signal per training's own handling of users with
no list/hashtag activity, just applied to 100% of live users instead of
a subset.
"""
import numpy as np

LISTHASH_FEATURE_ORDER = [
    "n_lists_member_of",
    "mean_list_follower_count",
    "mean_list_member_count",
    "mean_list_follower_member_ratio",
    "frac_private_lists",
    "total_hashtag_uses",
    "n_unique_hashtags_used",
    "mean_hashtag_tag_len",
    "frac_multilang_hashtags",
    "hashtag_reuse_rate",
    "has_lists",
    "has_hashtags",
]


def build_vector() -> np.ndarray:
    """Always-zero 12-dim vector — no user-specific input needed."""
    return np.zeros(len(LISTHASH_FEATURE_ORDER), dtype=np.float64)