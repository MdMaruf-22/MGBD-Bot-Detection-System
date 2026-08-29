"""
Section 1.6: neighborhood bot-ratio block. No edges are ever available
for a live user through this API, so every user is graph-isolated by
definition — social_bot_ratio/behavioral_bot_ratio fall back to the
persisted CLASS_PRIOR, and both *_isolated flags are always 1.
"""
import json

import numpy as np
from django.conf import settings

# TODO (you): confirm this is the actual filename you exported class_prior.json as.
CLASS_PRIOR_PATH = settings.ARTIFACTS_DIR / "class_prior.json"

_class_prior = None


def _get_class_prior() -> float:
    global _class_prior
    if _class_prior is None:
        with open(CLASS_PRIOR_PATH) as f:
            _class_prior = json.load(f)["value"]
    return _class_prior


NEIGHBOR_FEATURE_ORDER = [
    "social_bot_ratio",
    "behavioral_bot_ratio",
    "social_isolated",
    "behavioral_isolated",
]


def build_vector() -> np.ndarray:
    prior = _get_class_prior()
    return np.array([prior, prior, 1.0, 1.0], dtype=np.float64)