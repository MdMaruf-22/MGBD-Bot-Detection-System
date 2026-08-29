"""
Section 1.4: timeline block. Packs up to 150-200 tweets into <=16
char-budgeted windows (exact packing logic from the training notebook),
encodes each window with TwHIN-BERT (same model as feature_bio.py,
reused via the shared singleton), mean-pools tokens per window, then
mean-pools across windows to a single 768-dim user-level embedding.

TODO (you): MAX_LEN_PER_WINDOW below is assumed at 384 tokens per the
plan's Section 1.4 description — the training snippet you pasted didn't
show the tokenizer call itself, so confirm this matches your notebook's
actual `max_length` for window encoding.
"""
import numpy as np
import torch

from . import feature_bio

CHAR_BUDGET_PER_WINDOW = 1400
MAX_WINDOWS_PER_USER = 16
SEP_STR = "</s>"

# TODO (you): confirm against training notebook's tokenizer call for windows.
MAX_LEN_PER_WINDOW = 384


def pack_into_windows(
    tweets: list[str],
    char_budget: int = CHAR_BUDGET_PER_WINDOW,
    max_windows: int = MAX_WINDOWS_PER_USER,
) -> list[str]:
    """
    Exact port of the training notebook's pack_into_windows. `tweets`
    must already be most-recent-first (twitter_client.get_tweet_timeline
    returns them in that order already — no re-sort needed here).
    """
    windows, current, current_len = [], [], 0
    for tweet in tweets:
        t = tweet if tweet else ""
        t_len = len(t) + len(SEP_STR)
        if current and (current_len + t_len > char_budget):
            windows.append(SEP_STR.join(current))
            current, current_len = [], 0
            if len(windows) >= max_windows:
                break
        current.append(t)
        current_len += t_len
    if current and len(windows) < max_windows:
        windows.append(SEP_STR.join(current))
    return windows if windows else [""]


def build_timeline_vector(tweet_texts: list[str]) -> np.ndarray:
    """
    tweet_texts: list of raw tweet text strings, most-recent-first
    (pass [t["text"] for t in twitter_client.get_tweet_timeline(...)]).
    Returns a single 768-dim numpy vector — mean-pooled across all windows.
    """
    windows = pack_into_windows(tweet_texts)

    tokenizer, model = feature_bio._get_model()  # reuse the same loaded TwHIN-BERT
    inputs = tokenizer(
        windows,
        max_length=MAX_LEN_PER_WINDOW,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # Mean-pool tokens within each window (reusing feature_bio's pooling fn)...
    window_vecs = feature_bio._mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
    # ...then mean-pool across windows (dim=0) to a single 768-dim user vector.
    user_vec = window_vecs.mean(dim=0)

    return user_vec.numpy()