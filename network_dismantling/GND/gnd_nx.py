"""
GND – pure Python/networkx implementation.

Reference:
> Ren, X.-L., Gleinig, N., Helbing, D., Antulov-Fantulin, N. Generalized network
> dismantling. PNAS 116(14), 6554–6559 (2019). DOI: 10.1073/pnas.1806108116

Algorithm (per iteration), following ``GND.cpp``:
  1. Extract the GCC.
  2. Power-iterate the (shifted) graph Laplacian to get the Fiedler vector
     (``remove_strategy=3``: ``d_max I − L``; ``remove_strategy=1``: the weighted
     operator of ``multiplyByWeightLaplacian``).
  3. Split the GCC by the sign of the vector.
  4. Build the cut-edge subgraph (edges crossing the sign boundary).
  5. Greedy vertex cover on the cut graph, ordering by ``degree / cut_degree``
     (``vertex_cover`` in ``GND.cpp``).
  6. Remove the cover and repeat until the GCC is ``<= stop_condition``.

Performance (2026-11)
--------------------
The previous port rebuilt ``remaining_edges`` and recomputed every cover degree from
scratch inside the vertex-cover loop — ``O(|E_cut| * |V_cover|)`` per removed node,
i.e. cubic in the cut size. On a dense topology (a few thousand cut edges) a single
iteration took many minutes, which is why GND appeared to hang on real graphs.

The cover is now a genuine greedy pass on adjacency sets with a lazy heap keyed by
``(degree / cut_degree, order)`` — the same selection rule as ``GND.cpp``'s
``value[i] = degree[i] / degree_cover[i]`` with the first-strict-minimum tie-break —
at ``O(|E_cut| log |V_cover|)``. The per-iteration GCC adjacency is also built once
and shared by the sign-flip and cut-edge steps instead of being rebuilt per node.
"""

import heapq
from typing import Dict, List

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

__all__ = ["gnd_dismantle"]


def gnd_dismantle(G: nx.Graph, stop_condition: int, remove_strategy: int = 3,
                  maxiter: int = None, tol: float = 1e-6, seed: int = None) -> List[int]:
    """GND dismantler.

    Parameters
    ----------
    G : networkx.Graph
        Nodes must be 0..n-1.
    stop_condition : int
        Target size for the GCC.
    remove_strategy : int
        3 = unweighted (default), 1 = weighted.
    maxiter : int, optional
        Max power-iteration steps. Default: ``30 * log(n) * sqrt(log(n))``, like
        ``GND.cpp`` (which uses a fixed count rather than a tolerance).
    tol : float
        Kept for API compatibility; ``GND.cpp`` iterates a fixed number of times, so
        this value is not used.
    seed : int, optional
        Seed for the power-iteration initialiser.

    Returns
    -------
    List[int]
        Removal sequence.
    """
    if remove_strategy not in (1, 3):
        raise ValueError(f"Unknown remove_strategy: {remove_strategy}")
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()
    if maxiter is None:
        maxiter = int(30 * np.log(max(n, 2)) * np.sqrt(np.log(max(n, 2))))

    H = G.copy()
    removed: List[int] = []

    while True:
        gcc_nodes = _get_gcc(H)
        if len(gcc_nodes) <= stop_condition:
            break

        gcc_list = sorted(gcc_nodes)
        idx_map = {v: i for i, v in enumerate(gcc_list)}
        m = len(gcc_list)

        # GCC adjacency, built once and reused by every step below.
        gcc_adj: List[List[int]] = [[idx_map[u] for u in H.neighbors(v) if u in idx_map]
                                    for v in gcc_list]

        row, col = [], []
        for i, neighbours in enumerate(gcc_adj):
            for j in neighbours:
                row.append(i)
                col.append(j)
        A = csr_matrix((np.ones(len(row), dtype=float), (row, col)), shape=(m, m))
        degrees = np.asarray(A.sum(axis=1)).ravel()
        d_max = float(degrees.max()) if m else 0.0

        if remove_strategy == 3:
            x = rng.uniform(-1.0, 1.0, size=m)
            for _ in range(maxiter):
                # `GND.cpp` applies the shifted Laplacian twice per iteration and only
                # then removes the mean / normalises, i.e. x <- normalise(L^2 x).
                y = d_max * x - (degrees * x - A @ x)
                z = d_max * y - (degrees * y - A @ y)
                z -= z.mean()
                norm = np.linalg.norm(z)
                if not np.isfinite(norm) or norm < 1e-12:
                    break
                x = z / norm
        else:
            db = degrees * (degrees - 1) + A @ degrees
            x = rng.uniform(-1.0, 1.0, size=m)
            for _ in range(maxiter):
                y = (degrees - 1) * (A @ x) + A @ (degrees * x) + (d_max - db) * x
                z = (degrees - 1) * (A @ y) + A @ (degrees * y) + (d_max - db) * y
                z -= z.mean()
                norm = np.linalg.norm(z)
                if not np.isfinite(norm) or norm < 1e-12:
                    break
                x = z / norm
        eigvec = x

        # Sign partition, then flip nodes whose neighbourhood is entirely opposite.
        signs = np.sign(eigvec)
        for _ in range(5):
            flipped = False
            for i in range(m):
                neighbours = gcc_adj[i]
                if not neighbours:
                    continue
                if np.all(signs[neighbours] != signs[i]):
                    signs[i] = -signs[i]
                    flipped = True
            if not flipped:
                break

        # Cut-edge subgraph.
        cut_neighbours: Dict[int, List[int]] = {}
        for i in range(m):
            for j in gcc_adj[i]:
                if i < j and signs[i] != signs[j]:
                    cut_neighbours.setdefault(i, []).append(j)
                    cut_neighbours.setdefault(j, []).append(i)

        if not cut_neighbours:
            # Degenerate split: drop the highest-degree GCC node and continue.
            v = max(gcc_list, key=lambda u: H.degree(u))
            H.remove_node(v)
            removed.append(v)
            continue

        # `GND.cpp` passes `degree_one` (all ones) for strategy 3 and the GCC degrees
        # for strategy 1, and always minimises weight / cut_degree.
        weights = np.ones(m, dtype=float) if remove_strategy == 3 else degrees
        cover_order = _greedy_vertex_cover(cut_neighbours, weights)
        to_remove = [gcc_list[i] for i in cover_order]

        # Strategy 3 removes the largest current degree first, strategy 1 the smallest.
        to_remove.sort(key=lambda u: H.degree(u), reverse=(remove_strategy == 3))
        for u in to_remove:
            if u in H:
                H.remove_node(u)
                removed.append(u)

    return removed


def _greedy_vertex_cover(cut_neighbours: Dict[int, List[int]],
                         weights: np.ndarray) -> List[int]:
    """``GND.cpp``'s greedy cover: repeatedly take ``argmin weight / cut_degree``.

    Strategy 3 passes all-ones weights, so that rule reduces to "take the node covering
    the most remaining cut edges"; strategy 1 passes the GCC degrees. Ties keep the
    first strict minimum in ascending node order, like the C++ loop.
    Returns the cover nodes in removal order.

    Heap entries carry the cover degree they were pushed with, so an entry whose node
    has since lost neighbours is recognised as stale and rescheduled — comparing the
    key alone would accept outdated (smaller) keys.
    """
    adjacency = {i: set(neighbours) for i, neighbours in cut_neighbours.items()}
    cover_degree = {i: len(adjacency[i]) for i in adjacency}
    heap = [(float(weights[i]) / cover_degree[i], i, i, cover_degree[i])
            for i in adjacency]
    heapq.heapify(heap)

    covered: List[int] = []
    alive = set(adjacency)
    while heap and alive:
        _value, _order, u, degree_at_push = heapq.heappop(heap)
        if u not in alive or cover_degree[u] != degree_at_push:
            continue
        covered.append(u)
        alive.discard(u)
        for v in adjacency[u]:
            if v in alive:
                adjacency[v].discard(u)
                cover_degree[v] -= 1
                if cover_degree[v]:
                    heapq.heappush(heap, (float(weights[v]) / cover_degree[v], v, v,
                                          cover_degree[v]))
        adjacency[u].clear()
        cover_degree[u] = 0
    return covered


def _get_gcc(G: nx.Graph) -> set:
    """Return the set of nodes in the giant connected component."""
    if G.number_of_nodes() == 0:
        return set()
    return max(nx.connected_components(G), key=len)
