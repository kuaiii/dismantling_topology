"""
Explosive Immunization (EI) — pure Python/networkx implementation.

Reference:
> Clusella, P., Grassberger, P., Pérez-Reche, F.J., Politi, A. Immunization and
> Targeted Destruction of Networks using Explosive Percolation.
> Phys. Rev. Lett. 117, 208301 (2016). DOI: 10.1103/PhysRevLett.117.208301

Faithful port of ``Library/exploimmun.c`` + ``Library/scores.c``
--------------------------------------------------------------
The authors' C program starts with **every** node absent (``read_network`` sets
``graph[i].n = 0``) and then *grows* a set ``S`` of "present" nodes one at a time.
At each step it samples ``min(kk, |V \\ S|)`` candidates, scores each with
``count_sigma1`` / ``count_sigma2`` — both computed over the components of ``S`` —
and adds the arg-min (lowest score) node. ``g`` is the largest component of ``S``;
the program only records additions made while ``g <= threshold``, so the recorded
set is the prefix of ``S`` whose LCC has not yet exceeded the target.

Consequently ``S`` is the largest fragmented "keep" set the greedy rule can build,
and the **dismantling set is its complement** ``V \\ S``: removing ``V \\ S`` leaves
``S``, whose LCC is at most the target. That is the semantics implemented here.

Two defects of the previous version are fixed (both changed results, so old EI
numbers must not be reused):

1. ``_effective_degree`` recomputed a fresh vector each sweep (Jacobi update) and
   compared it to the previous one, which oscillates with period 2 — on BA(30, 2)
   the vector from sweep 1 reappears at sweep 3 — so the loop never terminated and
   EI hung on every graph. The authors' code updates **in place** (Gauss-Seidel);
   doing the same converges (a sweep cap remains as a safety net).
2. the removal order was "complement of the recorded set, sorted by degree", which
   throws away the method's own information. The complement is now ordered by the
   EI kernel itself: nodes that would merge the most/largest components of ``S``
   are the structural connectors, so they are removed first.

``S`` only ever grows, so its components are maintained with a union-find — this is
exactly what the C code's Newman–Ziff bookkeeping computes, at lower cost.
"""

from typing import List

import networkx as nx
import numpy as np

__all__ = ["ei_dismantle", "ei_keep_set", "effective_degree"]


class _DSU:
    __slots__ = ("parent", "size")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra


def effective_degree(G: nx.Graph, eff_thr: int = 6, max_sweeps: int = None) -> np.ndarray:
    """Authors' ``effective_degree``: in-place sweep, capped for guaranteed termination."""
    nodes = list(G.nodes())
    n = len(nodes)
    degrees = np.array([G.degree(v) for v in nodes], dtype=int)
    effective = degrees.copy()
    neighbours = [list(G.neighbors(v)) for v in nodes]
    previous = np.full(n, -1, dtype=int)
    cap = max_sweeps if max_sweeps is not None else 10 * n + 100
    sweeps = 0
    while sweeps < cap:
        sweeps += 1
        for i in range(n):
            count = 0
            for j in neighbours[i]:
                # `effective[j]` is the value written earlier in THIS sweep, matching
                # the C loop's `graph[i].neigh[j]->effective_degree`.
                if effective[j] <= eff_thr and degrees[j] > 1:
                    count += 1
            effective[i] = count
        if np.array_equal(effective, previous):
            break
        previous = effective.copy()
    effective_degree.sweeps = sweeps          # diagnostics for tests / docs
    return effective


def _sigma1(u: int, neighbours_of_u, present, dsu: _DSU, effective, u_index: int) -> float:
    seen, total = set(), 0.0
    for v in neighbours_of_u:
        if not present[v]:
            continue
        root = dsu.find(v)
        if root in seen:
            continue
        seen.add(root)
        total += np.sqrt(float(dsu.size[root])) - 1.0
    return float(effective[u_index]) + total


def _sigma2(u: int, neighbours_of_u, present, dsu: _DSU, n: int):
    """Return ``k + c2 / n`` (lower is preferred) and ``k`` (merge count, for ordering)."""
    seen, largest, second = set(), 0, 0
    for v in neighbours_of_u:
        if not present[v]:
            continue
        root = dsu.find(v)
        if root in seen:
            continue
        seen.add(root)
        size = dsu.size[root]
        if size > largest:
            second, largest = largest, size
        elif size > second:
            second = size
    return len(seen) + float(second) / float(n), len(seen)


def _grow_keep_set(G: nx.Graph, stop_condition: int, sigma: int, kk: int,
                   eff_thr: int, seed):
    """Run the authors' growth loop; return (keep order as indices, present mask)."""
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    adjacency = [[index[w] for w in G.neighbors(v)] for v in nodes]
    effective = effective_degree(G, eff_thr=eff_thr)

    present = np.zeros(n, dtype=bool)
    dsu = _DSU(n)
    largest = 0
    keep: List[int] = []

    while len(keep) < n:
        remaining = [i for i in range(n) if not present[i]]
        if not remaining:
            break
        if len(remaining) <= kk:
            candidates = remaining
        else:
            candidates = [remaining[int(i)] for i in
                          rng.choice(len(remaining), size=kk, replace=False)]

        best, best_score = None, float("inf")
        for u in candidates:
            if sigma == 1:
                score = _sigma1(u, adjacency[u], present, dsu, effective, u)
            else:
                score = _sigma2(u, adjacency[u], present, dsu, n)[0]
            if score < best_score:
                best, best_score = u, score

        # Tentatively add `best`; stop if that would push the keep set over the target.
        present[best] = True
        for v in adjacency[best]:
            if present[v] and v != best:
                dsu.union(best, v)
        root = dsu.find(best)
        if largest < dsu.size[root]:
            largest = dsu.size[root]
        keep.append(best)

        if largest > stop_condition:
            # The C program only records additions made while LCC(S) <= threshold, and
            # LCC(S) is monotone in S, so this addition (and everything after it) is
            # outside the useful prefix.
            present[best] = False
            keep.pop()
            break

    return [nodes[i] for i in keep], present, nodes


def ei_keep_set(G: nx.Graph, stop_condition: int, sigma: int = 1, kk: int = 1000,
                eff_thr: int = 6, seed: int = None) -> set:
    """The keep set ``S`` the authors' program builds (``V \\ S`` is the dismantling set)."""
    keep, _present, _nodes = _grow_keep_set(G, stop_condition, sigma, kk, eff_thr, seed)
    return set(keep)


def ei_dismantle(G: nx.Graph, stop_condition: int, sigma: int = 1, kk: int = 1000,
                 eff_thr: int = 6, seed: int = None) -> List[int]:
    """Explosive Immunization: build the keep set, return ``V \\ keep`` as the order."""
    if sigma not in (1, 2):
        raise ValueError(f"Unknown sigma: {sigma}")
    if G.number_of_nodes() == 0:
        return []

    _keep, present, nodes = _grow_keep_set(G, stop_condition, sigma, kk, eff_thr, seed)
    n = len(nodes)

    # Order the removal set with EI's own kernel. EI is a *set-valued* method: the C
    # program prints the keep set and the reference review framework orders the
    # complement by node id. We instead rank the complement by how strongly it would
    # merge components of the final keep set (sigma-2 merge count, sigma-1 kernel for
    # the sigma=1 variant): the most connective nodes go first, which keeps the
    # intermediate LCC trajectory lower without changing the set.
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = [[index[w] for w in G.neighbors(v)] for v in nodes]
    effective = effective_degree(G, eff_thr=eff_thr)
    dsu = _DSU(n)
    for i in range(n):
        if not present[i]:
            continue
        for j in adjacency[i]:
            if present[j]:
                dsu.union(i, j)

    removed = [i for i in range(n) if not present[i]]

    def priority(i: int):
        if sigma == 1:
            return _sigma1(i, adjacency[i], present, dsu, effective, i)
        return _sigma2(i, adjacency[i], present, dsu, n)[1]

    removed.sort(key=lambda i: (-priority(i), -G.degree(nodes[i]), str(nodes[i])))
    return [nodes[i] for i in removed]
