"""TAD — Trophic-Analysis-based Dismantling (Nature Communications, 2026).

Reference
---------
Xueming Liu, Jiawen Hu, Yumei Wang, Yang-Yu Liu, Hai-Tao Zhang,
"Optimal dismantling of directed networks", Nature Communications 17, 7866 (2026).
doi:10.1038/s41467-026-74467-1  (arXiv:2512.11416)

Method (paper, Fig. 1 and Eq. 1)
--------------------------------
1. Trophic levels ``h`` of the directed network (MacKay et al., trophic analysis):
   the least-squares solution of  ``(diag(k_in + k_out) - A - A^T) h = k_in - k_out``,
   shifted so that ``min(h) = 0``.
2. Network incoherence (NI) centrality of node ``i``::

       F_i = sum_j Ahat_ij * (|h_j - h_i| + 1)^2

   where ``Ahat`` only keeps *backward* links (``h_j < h_i``), attributed to both
   endpoints. ``(|h_j - h_i| + 1)^2`` is the weight of that backward link, so a
   high-``F_i`` node sits on many / long hierarchical violations, i.e. on the
   directed cycles that sustain the giant strongly connected component (GSCC).
3. Nodes are removed in descending ``F_i`` order; the ranking is computed once
   (static ordering), as in the authors' ``TAD_analysis.py``.

This module reproduces the authors' arithmetic line by line — including the
``np.where(gap >= 0, 1, gap)`` trick that zeroes the forward-link contributions —
but uses ``scipy.sparse`` for the Laplacian, so networks with O(1e5) nodes do not
need a dense ``n x n`` matrix.

Directed vs undirected input
----------------------------
NI centrality is defined only for directed networks. On a *symmetric* graph every
link is reciprocal, ``k_in == k_out`` and the right-hand side of the linear system
is zero, so ``h`` collapses to a constant, every ``F_i`` is 0 and the ranking
degenerates to the (arbitrary) node order. That is a mathematical property of the
measure, not an implementation detail.

``tad_order`` therefore asks for an explicit ``orientation`` on undirected input:

* ``"random"``     — fixed-seed uniformly random orientation (documented default).
                     Deterministic, and the only orientation apart from the
                     (degenerate) bidirected one that leaves cycles to attack.
* ``"bidirected"`` — every link becomes a 2-cycle; reproduces the degeneracy above
                     and is kept for completeness / for auditing the claim.

Any acyclic orientation (BFS, degree, ...) makes ``F == 0`` everywhere and is
rejected for the same reason.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsmr

__all__ = [
    "trophic_levels",
    "trophic_incoherence",
    "ni_centrality",
    "orient_undirected",
    "tad_order",
    "tad_dismantle",
    "tad_scores",
]

ORIENTATIONS = ("random", "bidirected")

# The undirected-input warning is emitted once per process, not once per graph.
_UNDIRECTED_WARNED = False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _prepare(G: nx.Graph) -> nx.DiGraph:
    """DiGraph view of the input with self-loops dropped.

    ``nx.DiGraph(G)`` keeps each undirected edge once in the given orientation and
    collapses multi-edges, so callers always see a simple directed graph.
    """
    D = nx.DiGraph(G)
    D.remove_edges_from(nx.selfloop_edges(D))
    return D


def _adjacency(G: nx.Graph, nodes: Sequence) -> csr_matrix:
    return csr_matrix(
        nx.to_scipy_sparse_array(G, nodelist=list(nodes), weight=None, dtype=float, format="csr")
    )


def orient_undirected(G: nx.Graph, rule: str = "random", seed: int = 0) -> nx.DiGraph:
    """Give an undirected graph one link direction per edge (``random``/``bidirected``)."""
    if G.is_directed():
        raise ValueError("orient_undirected expects an undirected graph")
    if rule not in ORIENTATIONS:
        raise ValueError(
            f"unknown orientation rule {rule!r}; choose one of {ORIENTATIONS} "
            "(an acyclic orientation makes every NI score zero)"
        )
    edges = [(u, v) for u, v in G.edges()]
    if rule == "bidirected":
        D = nx.DiGraph()
        D.add_nodes_from(G.nodes())
        for u, v in edges:
            D.add_edge(u, v)
            D.add_edge(v, u)
        D.remove_edges_from(nx.selfloop_edges(D))
        return D

    rng = np.random.default_rng(seed)
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes())
    for u, v in edges:
        if u == v:
            continue
        if rng.random() < 0.5:
            D.add_edge(u, v)
        else:
            D.add_edge(v, u)
    return D


# ---------------------------------------------------------------------------
# trophic analysis
# ---------------------------------------------------------------------------
def trophic_levels(G: nx.Graph, nodes: Optional[Sequence] = None) -> np.ndarray:
    """Trophic levels ``h`` (``min(h) == 0``) of a directed network.

    Solves ``(diag(k_in + k_out) - A - A^T) h = k_in - k_out`` with LSMR, exactly
    like the authors' ``get_levels``. For undirected input a link is treated as a
    2-cycle (``k_in == k_out`` for every node, so ``h`` is constant).
    """
    G = _prepare(G)
    nodes = list(G.nodes()) if nodes is None else list(nodes)
    if not nodes:
        return np.zeros(0, dtype=float)

    A = _adjacency(G, nodes)
    w_in = np.asarray(A.sum(axis=0)).ravel()
    w_out = np.asarray(A.sum(axis=1)).ravel()
    u = w_in + w_out
    v = w_in - w_out
    laplacian = diags(u) - A - A.T
    h = lsmr(laplacian, v)[0]
    return h - h.min()


def trophic_incoherence(G: nx.Graph, h: Optional[np.ndarray] = None) -> float:
    """Network-level trophic incoherence ``F = sum_ij A_ij (h_j - h_i - 1)^2 / sum_ij A_ij``."""
    G = _prepare(G)
    nodes = list(G.nodes())
    if not nodes:
        return 0.0
    A = _adjacency(G, nodes)
    total = float(A.sum())
    if total == 0.0:
        return 0.0
    h = trophic_levels(G, nodes) if h is None else np.asarray(h, dtype=float).reshape(-1)
    coo = A.tocoo()
    # coo.row = i (source), coo.col = j (target); the paper's term is (h_j - h_i - 1)^2.
    values = np.square(h[coo.col] - h[coo.row] - 1.0)
    return float(values.sum() / total)


def ni_centrality(G: nx.Graph, h: Optional[np.ndarray] = None,
                  nodes: Optional[Sequence] = None) -> np.ndarray:
    """Network incoherence centrality ``F_i`` for every node, in ``nodes`` order."""
    G = _prepare(G)
    nodes = list(G.nodes()) if nodes is None else list(nodes)
    if not nodes:
        return np.zeros(0, dtype=float)
    A = _adjacency(G, nodes)
    h = trophic_levels(G, nodes) if h is None else np.asarray(h, dtype=float).reshape(-1)
    if h.size != len(nodes):
        raise ValueError(f"h has {h.size} entries for {len(nodes)} nodes")

    coo = A.tocoo()
    gap = h[coo.col] - h[coo.row]            # gap = h_j - h_i, per directed link
    # The authors' `np.where(gap >= 0, 1, gap)` zeroes forward links before squaring;
    # equivalently keep backward links with weight (|h_j - h_i| + 1)^2.
    weight = np.where(gap >= 0, 0.0, np.square(gap - 1.0))
    score = np.bincount(coo.row, weights=weight, minlength=len(nodes))
    score += np.bincount(coo.col, weights=weight, minlength=len(nodes))
    return score


def tad_scores(G: nx.Graph, orientation: Optional[str] = None, seed: int = 0):
    """Return ``(nodes, h, F_i, F)`` for inspection / plotting."""
    D = _with_orientation(G, orientation)
    nodes = list(D.nodes())
    h = trophic_levels(D, nodes)
    score = ni_centrality(D, h, nodes)
    return nodes, h, score, trophic_incoherence(D, h)


def _with_orientation(G: nx.Graph, orientation: Optional[str], seed: int = 0) -> nx.DiGraph:
    global _UNDIRECTED_WARNED
    if G.is_directed():
        if orientation not in (None, "native"):
            raise ValueError(
                f"graph is already directed; orientation={orientation!r} is not applicable"
            )
        return _prepare(G)

    rule = "random" if orientation is None else orientation
    if rule == "native":
        raise ValueError("orientation='native' needs a directed graph")
    if rule == "random" and orientation is None and not _UNDIRECTED_WARNED:
        _UNDIRECTED_WARNED = True
        warnings.warn(
            "TAD received an undirected graph; NI centrality is zero for every node on "
            "symmetric input, so a fixed-seed uniform random orientation (seed=0) is "
            "applied. Pass orientation='bidirected' to reproduce the degenerate case, "
            "or feed the network's real direction as a DiGraph.",
            RuntimeWarning,
            stacklevel=3,
        )
    return _prepare(orient_undirected(G, rule=rule, seed=seed))


# ---------------------------------------------------------------------------
# ordering / dismantling
# ---------------------------------------------------------------------------
def tad_order(G: nx.Graph, orientation: Optional[str] = None, seed: int = 0) -> List:
    """Static TAD ranking: nodes in descending NI centrality (full permutation)."""
    D = _with_orientation(G, orientation, seed)
    nodes = list(D.nodes())
    if not nodes:
        return []
    h = trophic_levels(D, nodes)
    score = ni_centrality(D, h, nodes)
    # The authors' `np.argsort(up)[::-1]` (ascending sort, then reversed), kept
    # literal so that exact ties resolve the same way as in TAD_analysis.py.
    order = np.argsort(score)[::-1]
    return [nodes[int(i)] for i in order]


def _residual_target_size(G: nx.Graph, target: str) -> int:
    if target == "lcc":
        return max((len(c) for c in nx.connected_components(G)), default=0)
    if target == "gscc":
        D = G if G.is_directed() else G.to_directed()
        return max((len(c) for c in nx.strongly_connected_components(D)), default=0)
    raise ValueError(f"unknown target {target!r}; use 'lcc' or 'gscc'")


def tad_dismantle(G: nx.Graph, stop_condition: int = 1, target: str = "lcc",
                  orientation: Optional[str] = None, seed: int = 0) -> List:
    """Remove nodes in descending NI centrality until the residual size <= stop_condition.

    Parameters
    ----------
    target : {"lcc", "gscc"}
        ``"lcc"`` (default) truncates on the largest (weakly) connected component,
        the convention of the rest of this library; ``"gscc"`` is the paper's own
        target and needs directed input to mean anything.
    """
    order = tad_order(G, orientation=orientation, seed=seed)
    residual = G.copy()
    sequence: List = []
    for node in order:
        sequence.append(node)
        residual.remove_node(node)
        if residual.number_of_nodes() == 0 or _residual_target_size(residual, target) <= stop_condition:
            break
    return sequence
