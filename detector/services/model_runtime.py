"""
Model architecture (verbatim from training notebook) + the full
2343-dim vector assembly + isolated-node inference.

Architecture confirmed from training: GatedEmbeddingFusion projects the
4 modality blocks (bio/timeline/vision/tabular) into a shared 256-dim
space and gates them, then InductiveHeteroRGCN runs 2 SAGEConv-based
HeteroConv layers with residual connections over a 10-relation
heterogeneous graph, followed by a 2-class (human=0, bot=1) classifier
head — confirmed via `n_bot = (data['user'].y == 1).sum()` in training.

Isolated-node serving strategy (per your explicit direction): rather
than skipping the conv layers, we give the single live-inference user
node a self-loop edge for EVERY one of the 10 relation types the model
was trained with. This lets SAGEConv/BatchNorm/residual all run exactly
as trained, just with zero external neighbor contribution — the closest
honest approximation to a genuinely isolated training node.

TODO (you): confirm these two artifact filenames/values against what
you actually exported:
  - MODEL_CHECKPOINT_PATH  (the state_dict — BEST_CKPT from training,
    i.e. best_bot_detection_gated_fixed.pt, saved via
    torch.save(model.state_dict(), BEST_CKPT) — a RAW state_dict, not
    wrapped in a {'model_state_dict': ...} dict like the LATEST_CKPT
    resume-checkpoint was. If you instead only have the LATEST_CKPT
    (resume) version, see the loading fallback below — it handles both.
  - TABULAR_STANDARD_SCALER_PATH (the SECOND scaler — StandardScaler
    fit on the full 39-dim tabular block [2304:2343], train-split only.
    This is DIFFERENT from feature_metadata.py's RobustScaler, which
    only covers the 11 continuous meta features. Do not confuse the two.)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from django.conf import settings
from torch_geometric.nn import HeteroConv, SAGEConv

from . import feature_bio, feature_listhash, feature_metadata, feature_neighbor, feature_timeline, feature_vision

# --- Confirmed training constants ---
RELATIONS = [
    "following", "followers", "mention", "retweet",
    "reply", "quote", "like", "co_member",
    "co_discuss", "co_contain",
]
EDGE_TYPES = [("user", rel, "user") for rel in RELATIONS]

OUT_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3  # irrelevant at eval() time (dropout disabled), kept for architecture match

# TODO (you): confirm this matches your exported checkpoint filename.
MODEL_CHECKPOINT_PATH = settings.ARTIFACTS_DIR / "best_bot_detection_gated_fixed.pt"

# TODO (you): confirm this matches the SECOND scaler you exported
# (StandardScaler fit on the full 39-dim tabular block, train-split only).
TABULAR_STANDARD_SCALER_PATH = settings.ARTIFACTS_DIR / "tabular_standard_scaler.joblib"

BOT_LABEL_INDEX = 1  # confirmed: y=1 is bot, y=0 is human


# --- Architecture (verbatim from training notebook) ---

class GatedEmbeddingFusion(nn.Module):
    def __init__(self, text_dim=768, time_dim=768, vision_dim=768, tab_dim=39,
                 out_dim=256, dropout=0.3):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, out_dim)
        self.time_proj = nn.Linear(time_dim, out_dim)
        self.vision_proj = nn.Linear(vision_dim, out_dim)
        self.tab_proj = nn.Linear(tab_dim, out_dim)

        combined_dim = out_dim * 4
        self.fusion_layer = nn.Sequential(
            nn.Linear(combined_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.gate = nn.Sequential(
            nn.Linear(combined_dim, out_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        text_feat = x[:, 0:768]
        time_feat = x[:, 768:1536]
        vision_feat = x[:, 1536:2304]
        tab_feat = x[:, 2304:2343]

        h_text = F.silu(self.text_proj(text_feat))
        h_time = F.silu(self.time_proj(time_feat))
        h_vision = F.silu(self.vision_proj(vision_feat))
        h_tab = F.silu(self.tab_proj(tab_feat))

        h_combined = torch.cat([h_text, h_time, h_vision, h_tab], dim=-1)
        fused = self.fusion_layer(h_combined)
        gating_weights = self.gate(h_combined)

        dummy_attn = torch.zeros(x.shape[0], 4, 4, device=x.device)
        return fused * gating_weights, dummy_attn


class InductiveHeteroRGCN(nn.Module):
    def __init__(self, edge_types, out_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.fusion_module = GatedEmbeddingFusion(out_dim=out_dim, dropout=dropout)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for _ in range(num_layers):
            conv_dict = {edge_type: SAGEConv(out_dim, out_dim, aggr="mean") for edge_type in edge_types}
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))
            self.bns.append(nn.BatchNorm1d(out_dim))
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(out_dim // 2, 2)
        )

    def forward(self, x_dict, edge_index_dict):
        h, attn_weights = self.fusion_module(x_dict["user"])
        curr_x_dict = {"user": h}
        for conv, bn in zip(self.convs, self.bns):
            out_dict = conv(curr_x_dict, edge_index_dict)
            h_out = F.silu(bn(out_dict["user"]))
            curr_x_dict = {"user": curr_x_dict["user"] + self.dropout(h_out)}
        return self.classifier(curr_x_dict["user"]), attn_weights


# --- Singleton model + scaler loading ---

_model = None
_tabular_scaler = None


def _get_model() -> InductiveHeteroRGCN:
    global _model
    if _model is None:
        model = InductiveHeteroRGCN(edge_types=EDGE_TYPES, out_dim=OUT_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT)
        checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        # Handle both a raw state_dict (BEST_CKPT) and a wrapped resume
        # checkpoint dict (LATEST_CKPT, which nests it under 'model_state_dict').
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict)
        model.eval()
        _model = model
    return _model


def _get_tabular_scaler():
    global _tabular_scaler
    if _tabular_scaler is None:
        import joblib
        _tabular_scaler = joblib.load(TABULAR_STANDARD_SCALER_PATH)
    return _tabular_scaler


# --- Vector assembly (Sections 1.1-1.6 combined into the 2343-dim input) ---

def build_feature_vector(user_info: dict, tweet_texts: list[str]) -> np.ndarray:
    """
    Assembles the full 2343-dim model input:
      [0:768]     bio (TwHIN-BERT)
      [768:1536]  timeline (TwHIN-BERT, window-pooled)
      [1536:2304] vision (CLIP)
      [2304:2343] tabular block (39), SEPARATELY StandardScaler'd:
                    meta(17, RobustScaler'd) + listhash(12) + flags(6) + neighbor(4)
    """
    description = user_info.get("description")
    profile_picture_url = user_info.get("profilePicture")

    bio_vec = feature_bio.encode_bio(description)
    timeline_vec = feature_timeline.build_timeline_vector(tweet_texts)
    vision_vec, has_valid_image, has_default_image = feature_vision.encode_profile_image(profile_picture_url)
    meta_vec = feature_metadata.build_scaled_vector(user_info)
    listhash_vec = feature_listhash.build_vector()
    neighbor_vec = feature_neighbor.build_vector()

    flags_vec = np.array([
        int(bool(description)),      # has_bio
        int(bool(tweet_texts)),      # has_timeline
        int(bool(profile_picture_url)),  # has_vision
        1,                            # has_metadata — always available from user/info
        has_valid_image,
        has_default_image,
    ], dtype=np.float64)

    # Confirmed order: meta -> listhash -> flags -> neighbor (39 dims total)
    tabular_raw = np.concatenate([meta_vec, listhash_vec, flags_vec, neighbor_vec])
    tabular_scaled = _get_tabular_scaler().transform(tabular_raw.reshape(1, -1)).flatten()

    return np.concatenate([bio_vec, timeline_vec, vision_vec, tabular_scaled]).astype(np.float32)


# --- Isolated-node graph construction + inference ---

def _build_isolated_edge_index_dict() -> dict:
    """
    Single-node graph (node index 0). One self-loop edge per relation
    type the model was trained with, per your explicit direction —
    lets SAGEConv/BatchNorm/residual all run exactly as trained.
    """
    self_loop = torch.tensor([[0], [0]], dtype=torch.long)
    return {edge_type: self_loop for edge_type in EDGE_TYPES}


def predict(user_info: dict, tweet_texts: list[str]) -> dict:
    """
    Full pipeline: assemble the 2343-dim vector, run the trained model
    on a single-node isolated subgraph, return bot probability + label.
    """
    vector = build_feature_vector(user_info, tweet_texts)

    x_dict = {"user": torch.tensor(vector, dtype=torch.float32).unsqueeze(0)}
    edge_index_dict = _build_isolated_edge_index_dict()

    model = _get_model()
    with torch.no_grad():
        logits, _ = model(x_dict, edge_index_dict)
        probs = F.softmax(logits, dim=1).squeeze(0)

    bot_probability = probs[BOT_LABEL_INDEX].item()
    predicted_label = "bot" if bot_probability >= 0.5 else "human"

    return {
        "predicted_label": predicted_label,
        "bot_probability": bot_probability,
        "human_probability": probs[1 - BOT_LABEL_INDEX].item(),
    }