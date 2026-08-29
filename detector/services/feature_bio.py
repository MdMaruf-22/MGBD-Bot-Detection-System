"""
Section 1.2: bio block. Encodes user_info["description"] with
TwHIN-BERT-base — tokenize (max_len=128), mean-pool over non-padding
tokens. Empty/missing bio -> empty string, matching training's fillna("").
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "Twitter/twhin-bert-base"
MAX_LEN = 128

_tokenizer = None
_model = None


def _get_model():
    """Lazily load tokenizer + model once per process (singleton)."""
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.eval()  # inference only, no dropout/grad
    return _tokenizer, _model


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool over non-padding tokens only (attention_mask == 1)."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def encode_bio(description: str | None) -> np.ndarray:
    """
    Returns a 768-dim numpy vector for the given bio text.
    Empty/None input still produces a valid embedding (of the empty
    string), matching training's fillna("") behavior.
    """
    text = description or ""
    tokenizer, model = _get_model()

    inputs = tokenizer(
        text,
        max_length=MAX_LEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)

    pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
    return pooled.squeeze(0).numpy()