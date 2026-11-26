"""MIND — Message Iteration Network Dismantler (AAAI-26, oral), inference adapter.

Reference
---------
Haozhe Tian, Pietro Ferraro, Robert Shorten, Mahdi Jalili, Homayoun Hamedmoghadam,
"Learning Network Dismantling Without Handcrafted Inputs", AAAI 2026 (oral),
arXiv:2508.00706 — code: https://github.com/HaozheTian/MIND-ND

What runs here
--------------
The released policy checkpoint (``upstream/saved/mind.ckpt``, 2.6 MB, SAC actor
trained on small synthetic graphs only) is loaded into the authors' own
``SACPolicy(16, 4, 6)`` and evaluated through their own ``DismantleEnv`` +
``validate`` loop: one node per step, greedy arg-max action, and their
small-component pruning (components below 10% of n are dropped from the state).

``upstream/`` is the official source tree at commit ``80d5b3c`` with two
non-numerical changes:

* intra-package imports were made relative (``from env.graph_pool import ...`` ->
  ``from .graph_pool import ...``) so the vendored copy cannot shadow the
  top-level modules ``env`` / ``networks`` / ``utils`` of any other package;
* ``utils/graph_data.py`` builds the index tensors as ``torch.int64`` explicitly
  (upstream commit for the same fix: PyTorch on Windows keeps NumPy's int32 for
  small arrays and PyG's scatter then refuses the indices).

Model, weights, action rule and stopping rule are untouched.
"""

from __future__ import annotations

import contextlib
import io
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import networkx as nx

__all__ = ["DEFAULT_CHECKPOINT", "mind_order", "mind_dismantle", "clear_cache"]

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "upstream" / "saved" / "mind.ckpt"
UPSTREAM_ROOT = Path(__file__).resolve().parent / "upstream"

# SACPolicy(num_features=16, num_heads=4, num_mps=6) is fixed by the checkpoint.
NUM_FEATURES, NUM_HEADS, NUM_MPS = 16, 4, 6


def _import_upstream():
    """Import the vendored MIND modules (relative imports keep the namespace clean)."""
    # `upstream` is a sub-package of network_dismantling.MIND; import it by name.
    from network_dismantling.MIND import upstream as pkg  # noqa: F401
    from network_dismantling.MIND.upstream.env import DismantleEnv
    from network_dismantling.MIND.upstream.networks.dismantle import SACPolicy
    from network_dismantling.MIND.upstream.utils import validate

    return DismantleEnv, SACPolicy, validate


@lru_cache(maxsize=2)
def _load_policy(checkpoint: str, device: str):
    import torch

    _, SACPolicy, _ = _import_upstream()
    policy = SACPolicy(NUM_FEATURES, NUM_HEADS, NUM_MPS).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if "policy_state_dict" not in payload:
        raise ValueError(f"{checkpoint} has no 'policy_state_dict'; not a MIND checkpoint")
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy


def clear_cache() -> None:
    """Drop the cached policy (e.g. after moving to another device)."""
    _load_policy.cache_clear()


def _to_igraph(G: nx.Graph):
    import igraph as ig

    nodes = list(G.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    undirected = G.to_undirected() if G.is_directed() else G
    g = ig.Graph(n=len(nodes),
                 edges=[(index[u], index[v]) for u, v in undirected.edges()],
                 directed=False)
    g["name"] = "custom_graph"
    return g, nodes


def _truncate_by_lcc(G: nx.Graph, order: List, stop_condition: int) -> List:
    """Keep the official removal order only up to the requested LCC threshold."""
    residual = G.copy()
    sequence: List = []
    for node in order:
        if node not in residual:
            continue
        sequence.append(node)
        residual.remove_node(node)
        lcc = max((len(c) for c in nx.connected_components(residual)), default=0)
        if lcc <= stop_condition:
            break
    return sequence


def mind_order(G: nx.Graph, model_path: Optional[str] = None, device: Optional[str] = None,
               verbose: bool = False) -> List:
    """Official MIND removal order (a full walk of the residual-state policy).

    Returns the nodes in the order the policy deletes them. Nodes that MIND's own
    small-component pruning removes from the state are not part of the order, so
    the returned list can be shorter than ``len(G)``; callers that need a full
    permutation fill the rest themselves (``dismantle`` does it by degree).
    """
    if G.number_of_nodes() == 0:
        return []

    import numpy as np
    import torch

    DismantleEnv, _, validate = _import_upstream()

    checkpoint = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"MIND checkpoint not found: {checkpoint}. It ships with this repository "
            "(network_dismantling/MIND/upstream/saved/mind.ckpt); re-download it from "
            "https://github.com/HaozheTian/MIND-ND if it is missing."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(torch.device(device))
    policy = _load_policy(str(checkpoint.resolve()), device)

    g, nodes = _to_igraph(G)
    if not g.ecount():
        # No links at all: the policy has nothing to score, degree order is exact.
        return nodes

    env = DismantleEnv(graph_data=[g], batch_size=1, is_val=True)
    sink = contextlib.redirect_stdout(io.StringIO())
    if verbose:
        auc, curve, removals = validate(env, policy, log_removals=True)
    else:
        with sink:
            auc, curve, removals = validate(env, policy, log_removals=True)

    if not removals:
        return []
    raw = [int(x) for x in removals[0]]
    order = [nodes[i] for i in raw if 0 <= i < len(nodes)]
    # Guard against a policy that repeats a node (observed only on degenerate input).
    seen, unique = set(), []
    for node in order:
        if node not in seen:
            seen.add(node)
            unique.append(node)
    return unique


def mind_dismantle(G: nx.Graph, stop_condition: int = 1, model_path: Optional[str] = None,
                   device: Optional[str] = None, verbose: bool = False) -> List:
    """MIND order truncated at the library-wide LCC threshold."""
    order = mind_order(G, model_path=model_path, device=device, verbose=verbose)
    if not order:
        return []
    return _truncate_by_lcc(G, order, stop_condition)
