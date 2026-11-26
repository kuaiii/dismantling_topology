"""TAD: trophic-analysis-based dismantling of directed networks (Nat. Commun. 2026)."""

from .tad_nx import (
    ORIENTATIONS,
    ni_centrality,
    orient_undirected,
    tad_dismantle,
    tad_order,
    tad_scores,
    trophic_incoherence,
    trophic_levels,
)

__all__ = [
    "ORIENTATIONS",
    "ni_centrality",
    "orient_undirected",
    "tad_dismantle",
    "tad_order",
    "tad_scores",
    "trophic_incoherence",
    "trophic_levels",
]
