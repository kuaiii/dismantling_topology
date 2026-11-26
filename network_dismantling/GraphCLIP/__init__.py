"""GraphCLIP: text-attributed graph foundation model as a dismantling baseline (WWW 2025)."""

from .graphclip_nx import (
    DEFAULT_CHECKPOINT,
    TEXT_MODEL,
    ci2_scores,
    graph_sentence,
    graphclip_dismantle,
    graphclip_order,
    graphclip_scores,
    graphclip_train,
    node_sentences,
)

__all__ = [
    "DEFAULT_CHECKPOINT",
    "TEXT_MODEL",
    "ci2_scores",
    "graph_sentence",
    "graphclip_dismantle",
    "graphclip_order",
    "graphclip_scores",
    "graphclip_train",
    "node_sentences",
]
