"""GraphCLIP as a dismantling baseline (WWW 2025 graph foundation model).

Reference
---------
Yun Zhu et al., "GraphCLIP: Enhancing Transferability in Graph Foundation Models
for Text-Attributed Graphs", The Web Conference (WWW) 2025.
Code: https://github.com/ZhuYun97/GraphCLIP

What GraphCLIP is
-----------------
A text-attributed graph foundation model: a GPS graph encoder (12 layers, 1024
channels) is aligned with a **frozen** all-MiniLM-L6-v2 text tower by a symmetric
InfoNCE loss over (rooted subgraph, LLM-written graph summary) pairs. After
pretraining, a representation of a node's rooted subgraph is available with no
fine-tuning on the target graph.

What this module adds, and what it does *not* reproduce
------------------------------------------------------
GraphCLIP has no intervention head, so turning it into a dismantling method needs
a read-out. Following the reference project's GFM arm, we

1. render a deterministic structural *sentence* per node (degree, clustering,
   coreness, mean neighbour degree) and one per graph, because the library's
   topology instances carry no text attributes;
2. pretrain GraphCLIP's own objective (released architecture + loss, frozen MiniLM
   tower) on a pool of small synthetic graphs built from a fixed seed;
3. fit a ridge read-out from the 768-d node head to a radius-2 collective-influence
   score, and rank nodes by that read-out.

This is therefore *"GraphCLIP's objective trained on this library's graphs"*, **not**
the authors' released checkpoint: that checkpoint is Google-Drive-only, was trained
on text-attributed citation graphs, and has no intervention head. The single
configuration difference is deliberate and recorded in the checkpoint metadata.

Costs
-----
Training needs ``transformers`` (text tower) + a GPU is strongly recommended;
inference needs only torch / torch_geometric, because the frozen text tower is not
part of the saved artifact (only the graph encoder + ridge read-out are).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

__all__ = [
    "DEFAULT_CHECKPOINT",
    "TEXT_MODEL",
    "node_sentences",
    "graph_sentence",
    "ci2_scores",
    "graphclip_train",
    "graphclip_scores",
    "graphclip_order",
    "graphclip_dismantle",
]

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GRAPH_INPUT_DIM = 384
GRAPH_HID_DIM = 1024
GRAPH_LAYERS = 12
WALK_LENGTH = 32          # AddRandomWalkPE walk length (GraphCLIP default)
PE_DIM = 8
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "graphclip_nd.pt"


# ---------------------------------------------------------------------------
# deterministic text proxy (no text attributes exist on topology graphs)
# ---------------------------------------------------------------------------
def _structural_features(G: nx.Graph) -> np.ndarray:
    deg = dict(G.degree())
    UG = G.to_undirected() if G.is_directed() else G
    clustering = nx.clustering(UG)
    coreness = nx.core_number(UG) if UG.number_of_edges() else {u: 0 for u in UG.nodes()}
    nodes = list(G.nodes())
    X = np.zeros((len(nodes), 4), dtype=np.float32)
    for i, u in enumerate(nodes):
        if G.is_directed():
            neighbours = list(G.successors(u)) + list(G.predecessors(u))
        else:
            neighbours = list(G.neighbors(u))
        X[i] = [deg[u], clustering.get(u, 0.0), coreness.get(u, 0),
                float(np.mean([deg[v] for v in neighbours])) if neighbours else 0.0]
    return X


def node_sentences(G: nx.Graph) -> List[str]:
    """One deterministic structural sentence per node, in ``list(G.nodes())`` order."""
    X = _structural_features(G)
    return [f"Graph node with degree {int(r[0])}, clustering coefficient {r[1]:.3f}, "
            f"coreness {int(r[2])}, mean neighbour degree {r[3]:.2f}." for r in X]


def graph_sentence(G: nx.Graph) -> str:
    """Deterministic summary sentence (stands in for GraphCLIP's LLM summary)."""
    UG = G.to_undirected() if G.is_directed() else G
    n = UG.number_of_nodes()
    m = UG.number_of_edges()
    deg = np.array([d for _, d in UG.degree()], dtype=float) if n else np.zeros(1)
    comps = list(nx.connected_components(UG)) if n else []
    gcc = max((len(c) for c in comps), default=0)
    return (f"This is a {'directed' if G.is_directed() else 'undirected'} graph with "
            f"{n} nodes and {m} edges. Mean degree {deg.mean():.2f}; maximum degree "
            f"{int(deg.max())}; degree variance {deg.var():.2f}. Connected components "
            f"{len(comps)}; giant component size {gcc}.")


# ---------------------------------------------------------------------------
# collective-influence target for the read-out
# ---------------------------------------------------------------------------
def ci2_scores(G: nx.Graph) -> np.ndarray:
    """Radius-2 collective influence ``(k_i - 1) * sum_{j in d(i,2)} (k_j - 1)``."""
    UG = G.to_undirected() if G.is_directed() else G
    nodes = list(UG.nodes())
    index = {u: i for i, u in enumerate(nodes)}
    deg = dict(UG.degree())
    scores = np.zeros(len(nodes), dtype=np.float64)
    for u in nodes:
        frontier, seen = set(), {u}
        for _ in range(2):
            nxt = set()
            for v in (frontier or {u}):
                for w in UG.neighbors(v):
                    if w not in seen:
                        nxt.add(w)
            seen |= nxt
            frontier = nxt
        scores[index[u]] = (deg[u] - 1) * sum(deg[w] - 1 for w in frontier)
    return scores


# ---------------------------------------------------------------------------
# text tower (training only)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _text_tower(model_id: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return tokenizer, model


def embed_texts(texts: Sequence[str], device: str = "cpu") -> np.ndarray:
    """Frozen MiniLM sentence embeddings, mean-pooled exactly like GraphCLIP's tower."""
    import torch

    tokenizer, model = _text_tower(TEXT_MODEL)
    model.to(device)
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(list(texts[start:start + 64]), return_tensors="pt",
                              padding=True, truncation=True, max_length=96).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# rooted subgraph sampling (deterministic, no torch_sparse dependency)
# ---------------------------------------------------------------------------
def _walk_edges(adjacency: Dict, root, length: int, restart: float, rng) -> List:
    """Restart random walk from ``root``; returns the visited edge list."""
    edges, current = [], root
    for _ in range(length):
        neighbours = adjacency.get(current, ())
        if not neighbours or rng.random() < restart:
            current = root
            continue
        nxt = neighbours[int(rng.integers(len(neighbours)))]
        edges.append((current, nxt))
        current = nxt
    return edges


def _pair_data(edges, root, embedding, node_position, transform):
    import torch
    from torch_geometric.data import Data

    if not edges:
        edges = [(root, root)]
    node_ids = sorted({u for edge in edges for u in edge} | {root})
    local = {node: i for i, node in enumerate(node_ids)}
    src = torch.tensor([local[u] for u, _v in edges], dtype=torch.long)
    dst = torch.tensor([local[v] for _u, v in edges], dtype=torch.long)
    x = torch.from_numpy(embedding[[node_position[u] for u in node_ids]]).float()
    data = Data(x=x, edge_index=torch.stack([src, dst]),
                root_n_index=torch.tensor([local[root]], dtype=torch.long))
    return transform(data)


def _build_pairs(G: nx.Graph, embedding: np.ndarray, summary: str, walk_length: int,
                 restart: float, seed: int, transform):
    """One rooted-subgraph Data object per node, in ``list(G.nodes())`` order."""
    nodes = list(G.nodes())
    position = {u: i for i, u in enumerate(nodes)}
    adjacency = {u: sorted(G.neighbors(u)) for u in nodes}
    rng = np.random.default_rng(seed)
    pairs = []
    for u in nodes:
        data = _pair_data(_walk_edges(adjacency, u, walk_length, restart, rng), u,
                          embedding, position, transform)
        data.summary = summary          # the text side of the contrastive pair
        pairs.append(data)
    return pairs


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _pool_graphs(count: int, seed: int, n_min: int, n_max: int) -> List[tuple]:
    """Deterministic synthetic pool: BA / ER / WS graphs, named for the log."""
    rng = np.random.default_rng(seed)
    pool = []
    for i in range(count):
        n = int(rng.integers(n_min, n_max + 1))
        kind = ("ba", "er", "ws")[i % 3]
        if kind == "ba":
            g = nx.barabasi_albert_graph(n, max(2, int(rng.integers(2, 5))), seed=int(rng.integers(1 << 30)))
        elif kind == "er":
            g = nx.gnp_random_graph(n, float(rng.uniform(0.02, 0.05)), seed=int(rng.integers(1 << 30)))
        else:
            g = nx.watts_strogatz_graph(n, 4, 0.1, seed=int(rng.integers(1 << 30)))
        g.remove_edges_from(nx.selfloop_edges(g))
        if g.number_of_nodes() and nx.number_connected_components(g) > 1:
            g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
        pool.append((f"pool{i:02d}_{kind}{g.number_of_nodes()}", g))
    return pool


def graphclip_train(out_path: Optional[str] = None, *, pool_size: int = 12,
                    n_min: int = 100, n_max: int = 200, epochs: int = 3,
                    batch_size: int = 16, lr: float = 1e-4, walk_length: int = 32,
                    restart: float = 0.5, seed: int = 0, device: Optional[str] = None,
                    verbose: bool = True) -> dict:
    """Pretrain the GraphCLIP objective and fit the ridge read-out.

    Writes one artifact with the graph-encoder weights, the read-out, the
    training configuration and the pool identity, so results are attributable.
    """
    import torch
    from torch_geometric import seed_everything
    from torch_geometric.data import Batch as PyGBatch
    from torch_geometric.loader import DataListLoader
    from torch_geometric.transforms import AddRandomWalkPE

    from network_dismantling.GraphCLIP.upstream.models import GraphCLIP
    from network_dismantling.GraphCLIP.upstream.models.dp import calculate_loss, create_logits

    torch.set_num_threads(4)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(torch.device(device))
    seed_everything(seed)
    torch.manual_seed(seed)

    transform = AddRandomWalkPE(walk_length=WALK_LENGTH, attr_name="pe")
    pool = _pool_graphs(pool_size, seed, n_min, n_max)

    pairs, pool_meta = [], []
    for offset, (name, graph) in enumerate(pool):
        embedding = embed_texts(node_sentences(graph), device=device)
        pairs.extend(_build_pairs(graph, embedding, graph_sentence(graph), walk_length,
                                  restart, seed + offset, transform))
        pool_meta.append({"graph": name, "n": graph.number_of_nodes(),
                          "m": graph.number_of_edges()})
        if verbose:
            print(f"  pool {name}: n={graph.number_of_nodes()} "
                  f"m={graph.number_of_edges()} pairs={len(pairs)}", flush=True)

    model = GraphCLIP(GRAPH_INPUT_DIM, GRAPH_HID_DIM, GRAPH_LAYERS, {"dropout": 0.0},
                      text_model="tiny").to(device)
    model.freeze_text()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    loader = DataListLoader(pairs, batch_size=batch_size, shuffle=True)
    tokenizer, text_model = _text_tower(TEXT_MODEL)
    text_model.to(device)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            optimizer.zero_grad()
            collated = PyGBatch.from_data_list(batch).to(device)
            graph_embeddings, _center = model.graph_model(
                collated.x, collated.pe, collated.edge_index, collated.batch,
                collated.root_n_index)
            tokens = tokenizer([d.summary for d in batch], return_tensors="pt",
                               padding=True, truncation=True, max_length=96).to(device)
            with torch.no_grad():
                text_embeddings = model.encode_text(tokens["input_ids"], None,
                                                    tokens["attention_mask"])
            logits_g, logits_t = create_logits(graph_embeddings, text_embeddings,
                                               model.logit_scale.exp())
            loss = calculate_loss(logits_g, logits_t, criterion)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch)
        history.append(round(total / max(1, len(pairs)), 5))
        if verbose:
            print(f"  epoch {epoch}/{epochs} loss {history[-1]}", flush=True)

    # ---------------------------------------------------------------- read-out
    model.eval()
    xs, ys = [], []
    for offset, (_name, graph) in enumerate(pool):
        embedding = embed_texts(node_sentences(graph), device=device)
        probe_pairs = _build_pairs(graph, embedding, graph_sentence(graph), walk_length,
                                   restart, 10_000 + offset, transform)
        xs.append(_encode_centers(model.graph_model, probe_pairs, device, batch_size))
        ys.append(ci2_scores(graph))
    X = np.concatenate(xs, axis=0).astype(np.float64)
    y = np.concatenate(ys, axis=0).astype(np.float64)
    probe = _fit_ridge(X, y)
    train_r2 = 1.0 - float(np.mean((_apply_ridge(X, probe) - y) ** 2)) / float(np.var(y))

    artifact = {
        "format": 1,
        "text_model": TEXT_MODEL,
        "config": {"graph_input_dim": GRAPH_INPUT_DIM, "graph_hid_dim": GRAPH_HID_DIM,
                   "graph_layers": GRAPH_LAYERS, "pe_dim": PE_DIM,
                   "walk_length": walk_length, "restart": restart},
        "graph_model": model.graph_model.state_dict(),
        "probe": probe,
        "target": "radius-2 collective influence",
        "pool": pool_meta,
        "history": history,
        "train_r2": train_r2,
        "seed": seed,
        "note": "GraphCLIP objective retrained on this library's synthetic pool; the "
                "authors' released checkpoint is not used (Drive-only, text-attributed "
                "citation graphs, no intervention head).",
    }
    path = Path(out_path) if out_path else DEFAULT_CHECKPOINT
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, path)
    if verbose:
        print(f"saved {path} | epochs={epochs} | read-out train R2={train_r2:.4f}", flush=True)
    return {"checkpoint": str(path), "train_r2": train_r2, "history": history,
            "pool": pool_meta}


# ---------------------------------------------------------------------------
# read-out + inference
# ---------------------------------------------------------------------------
def _fit_ridge(X: np.ndarray, y: np.ndarray) -> dict:
    """Closed-form ridge with an explicit intercept; returns the read-out artifact."""
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Z = (X - mean) / std
    Za = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    gram = Za.T @ Za
    lam = 1e-2 * np.trace(gram) / gram.shape[0]
    weights = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), Za.T @ y)
    return {"coef": weights[:-1].tolist(), "intercept": float(weights[-1]),
            "mean": mean.tolist(), "std": std.tolist(), "lambda": float(lam)}


def _apply_ridge(X: np.ndarray, probe: dict) -> np.ndarray:
    mean = np.asarray(probe["mean"], dtype=np.float64)
    std = np.asarray(probe["std"], dtype=np.float64)
    coef = np.asarray(probe["coef"], dtype=np.float64)
    return ((X.astype(np.float64) - mean) / std) @ coef + float(probe["intercept"])


def _encode_centers(encoder, pairs, device: str, batch_size: int = 64) -> np.ndarray:
    """768-d node head of the GPS encoder for every rooted subgraph."""
    import torch
    from torch_geometric.data import Batch

    out = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        batch = Batch.from_data_list(chunk).to(device)
        with torch.no_grad():
            _graph_emb, center = encoder(batch.x, batch.pe, batch.edge_index,
                                         batch.batch, batch.root_n_index)
        out.append(center.float().cpu().numpy())
    return np.concatenate(out, axis=0)


@lru_cache(maxsize=2)
def _load_artifact(path: str, device: str):
    import torch

    from network_dismantling.GraphCLIP.upstream.models.gt import GPS

    artifact = torch.load(path, map_location=device, weights_only=False)
    config = artifact["config"]
    encoder = GPS(in_dim=config["graph_input_dim"], channels=config["graph_hid_dim"],
                  out_dim=config["graph_hid_dim"], pe_dim=config["pe_dim"],
                  num_layers=config["graph_layers"], attn_type="multihead",
                  attn_kwargs={"dropout": 0.0}).to(device)
    encoder.load_state_dict(artifact["graph_model"])
    encoder.eval()
    return encoder, artifact


def graphclip_scores(G: nx.Graph, model_path: Optional[str] = None,
                     device: Optional[str] = None) -> np.ndarray:
    """Read-out score per node, in ``list(G.nodes())`` order (higher = remove first)."""
    import torch
    from torch_geometric.transforms import AddRandomWalkPE

    path = Path(model_path) if model_path else DEFAULT_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(
            f"GraphCLIP artifact not found: {path}. Build it once with\n"
            f"    python scripts/train_graphclip.py\n"
            "(see network_dismantling/GraphCLIP/graphclip_nx.py for the configuration)."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(torch.device(device))
    encoder, artifact = _load_artifact(str(path.resolve()), device)
    transform = AddRandomWalkPE(walk_length=WALK_LENGTH, attr_name="pe")

    embedding = embed_texts(node_sentences(G), device=device)
    pairs = _build_pairs(G, embedding, graph_sentence(G),
                         artifact["config"]["walk_length"], artifact["config"]["restart"],
                         0, transform)
    reps = _encode_centers(encoder, pairs, device)
    return _apply_ridge(reps, artifact["probe"])


def graphclip_order(G: nx.Graph, model_path: Optional[str] = None,
                    device: Optional[str] = None) -> List:
    """Nodes in descending read-out score (higher score = more critical)."""
    scores = graphclip_scores(G, model_path=model_path, device=device)
    nodes = list(G.nodes())
    return [nodes[int(i)] for i in np.argsort(scores)[::-1]]


def _truncate_by_lcc(G: nx.Graph, order: List, stop_condition: int) -> List:
    residual, sequence = G.copy(), []
    for node in order:
        sequence.append(node)
        residual.remove_node(node)
        if residual.number_of_nodes() == 0:
            break
        if max((len(c) for c in nx.connected_components(residual)), default=0) <= stop_condition:
            break
    return sequence


def graphclip_dismantle(G: nx.Graph, stop_condition: int = 1,
                        model_path: Optional[str] = None, device: Optional[str] = None) -> List:
    """GraphCLIP read-out order, truncated at the library-wide LCC threshold."""
    order = graphclip_order(G, model_path=model_path, device=device)
    return _truncate_by_lcc(G, order, stop_condition) if order else []
