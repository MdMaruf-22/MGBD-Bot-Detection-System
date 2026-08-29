"""
Section 1.3: vision block. Downloads the profile picture, encodes with
CLIP ViT-L/14 (vision_model -> pooler_output -> visual_projection ->
L2-normalize), plus two flags: has_valid_image, has_default_image.

TODO (you): the has_default_image check below is UNVERIFIED against a
real default-avatar URL from twitterapi.io (Section 1.3 of the plan
explicitly calls this out — training's check was against TwiBot-22's
old profile_image_url format, which may not match this API's URLs).
Test against any new/inactive account and adjust DEFAULT_AVATAR_MARKERS
if the pattern doesn't match.
"""
import io

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .twitter_client import download_profile_image

MODEL_NAME = "openai/clip-vit-large-patch14"

# TODO (you): verify against a real default-avatar URL. X's classic default
# ("egg"/gray silhouette) avatars are typically served from a shared static
# path rather than the per-user /profile_images/<user_id>/ pattern that
# real uploaded photos use (confirmed baseline: profile_images/2053244.../m8mdWZCG_normal.jpg).
DEFAULT_AVATAR_MARKERS = [
    "default_profile_normal",
    "default_profile_images",
]

_processor = None
_model = None


def _get_model():
    global _processor, _model
    if _model is None:
        _processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        _model = CLIPModel.from_pretrained(MODEL_NAME)
        _model.eval()
    return _processor, _model


def _is_default_avatar_url(url: str | None) -> bool:
    if not url:
        return True  # no URL at all -> treat as default/missing
    return any(marker in url for marker in DEFAULT_AVATAR_MARKERS)


def encode_profile_image(profile_picture_url: str | None) -> tuple[np.ndarray, int, int]:
    """
    Returns (768-dim CLIP embedding, has_valid_image flag, has_default_image flag).
    Falls back to a grey placeholder image if download/decode fails, per
    Section 1.3 — never raises up to the caller for a bad/missing image.
    """
    has_default = int(_is_default_avatar_url(profile_picture_url))

    image_bytes = download_profile_image(profile_picture_url) if profile_picture_url else None

    if image_bytes is None:
        # Grey placeholder fallback (Section 1.3): same size CLIP expects,
        # flat mid-grey. has_valid_image=0 signals this wasn't a real photo.
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        has_valid = 0
    else:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            has_valid = 1
        except Exception:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))
            has_valid = 0

    processor, model = _get_model()
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
        pooled_output = vision_outputs.pooler_output
        image_features = model.visual_projection(pooled_output)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    return image_features.squeeze(0).numpy(), has_valid, has_default