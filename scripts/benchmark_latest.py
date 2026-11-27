"""Benchmark the 2026 additions (TAD, MIND, GraphCLIP, AutoSND) against the classics.

Conventions follow ``scripts/compare_methods_v2.py``:

* stop condition ``max(1, int(0.10 * n))`` (10% of n), i.e. "dismantled" once the
  largest connected component is at most a tenth of the graph;
* ``r_auc``  — trapezoidal AUC of the normalised LCC trace, divided by the number of
  steps (lower is better);
* ``rem_num`` — removals needed to first cross the threshold (lower is better).

Usage
-----
    python scripts/benchmark_latest.py                    # synthetic + real, n <= 500
    python scripts/benchmark_latest.py --max-n 1000 --methods degree MIND TAD
    python scripts/benchmark_latest.py --include-autosnd  # needs AUTOSND_API_* env

AutoSND runs a fresh LLM search per graph, so it is opt-in. GraphCLIP needs the
artifact built by ``scripts/train_graphclip.py``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from network_dismantling.unified_interface import METHOD_REGISTRY, dismantle  # noqa: E402

DATASET = Path(__file__).resolve().parents[1] / "dataset"
REAL_ROOT = DATASET / "data" / "raw" / "train"
REAL_NAMES = ("Aarnet", "Abilene", "Geant2012", "AttMpls", "Aconet", "Agis")

# GND is left out of the defaults: it can stall on dense real topologies. Pass it
# explicitly with --methods if needed. EI_* are in the table: since the effective-degree
# fix (docs/README.md §4.6) they finish in well under a second at n=500.
BASELINES = ["degree", "pagerank", "CoreHD", "EI_s1", "EI_s2", "random"]
LATEST = ["TAD", "MIND", "GraphCLIP"]
STOCHASTIC = {"random", "EGND", "EI_s1", "EI_s2", "CoreHD", "GND"}


def synthetic_graphs(sizes=(200, 500), seed=7):
    graphs = {}
    for n in sizes:
        graphs[f"BA_{n}"] = nx.barabasi_albert_graph(n, 3, seed=seed)
        graphs[f"ER_{n}"] = nx.gnp_random_graph(n, 3.0 / n, seed=seed + 1)
        graphs[f"WS_{n}"] = nx.watts_strogatz_graph(n, 6, 0.1, seed=seed + 2)
    return {name: g for name, g in graphs.items() if nx.number_connected_components(g) == 1}


def real_graphs(max_n=500, limit=4):
    """Communication / infrastructure topologies shipped under dataset/data/raw/train."""
    graphs = {}
    paths = [REAL_ROOT / f"{name}.gml" for name in REAL_NAMES]
    paths += sorted(REAL_ROOT.glob("*.gml"))
    seen = set()
    for path in paths:
        if len(graphs) >= limit:
            break
        if not path.is_file() or path.stem in seen or path.stem.endswith("_test"):
            continue
        seen.add(path.stem)
        try:
            g = nx.read_gml(path)
        except Exception:                                    # noqa: BLE001 - skip bad files
            continue
        g = nx.Graph(g)
        g.remove_edges_from(nx.selfloop_edges(g))
        if g.number_of_nodes() < 8 or g.number_of_nodes() > max_n:
            continue
        if nx.number_connected_components(g) != 1:
            continue
        graphs[path.stem] = g
    return graphs


def r_auc(trace, n):
    """Repository convention: trapezoidal AUC over the full trace, divided by len(trace)."""
    if not trace:
        return 0.0
    frac = np.asarray(trace, dtype=float) / n
    integral = np.trapezoid(frac, dx=1.0) if hasattr(np, "trapezoid") else np.trapz(frac, dx=1.0)
    return float(integral / len(trace))


def evaluate(G, method, stop_condition, seed=42):
    n = G.number_of_nodes()
    kwargs = {"seed": seed} if method in STOCHASTIC else {}
    started = time.perf_counter()
    try:
        sequence = dismantle(G, method=method, stop_condition=stop_condition, **kwargs)
    except Exception as error:                               # noqa: BLE001
        return {"status": f"error: {type(error).__name__}: {str(error)[:120]}"}
    elapsed = time.perf_counter() - started

    residual = G.copy()
    full_trace, prefix = [], []
    removed_to_threshold, hit = n, False
    for i, node in enumerate(sequence, 1):
        if node in residual:
            residual.remove_node(node)
        lcc = max((len(c) for c in nx.connected_components(residual)), default=0)
        full_trace.append(lcc)
        if not hit:
            prefix.append(lcc)
            if lcc <= stop_condition:
                hit = True
                removed_to_threshold = i
    return {"status": "ok", "rem_num": removed_to_threshold,
            "r_auc": r_auc(full_trace, n), "auc_to_threshold": r_auc(prefix, n),
            "time_s": elapsed, "final_lcc": full_trace[-1] if full_trace else 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n", type=int, default=500, dest="max_n")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--include-autosnd", action="store_true", dest="include_autosnd")
    parser.add_argument("--repeats-stochastic", type=int, default=3, dest="repeats")
    parser.add_argument("--out", default="latest_methods_benchmark.csv")
    args = parser.parse_args()

    methods = args.methods or (BASELINES + LATEST + (["AutoSND"] if args.include_autosnd else []))
    missing = [m for m in methods if m not in METHOD_REGISTRY]
    if missing:
        raise SystemExit(f"unregistered methods: {missing}")

    graphs = {}
    graphs.update(synthetic_graphs())
    graphs.update(real_graphs(max_n=args.max_n))
    graphs = {name: g for name, g in graphs.items() if g.number_of_nodes() <= args.max_n}

    rows = []
    for name, G in graphs.items():
        n = G.number_of_nodes()
        stop_condition = max(1, int(0.10 * n))
        print(f"\n=== {name} (n={n}, m={G.number_of_edges()}, stop={stop_condition}) ===",
              flush=True)
        for method in methods:
            repeats = args.repeats if method in STOCHASTIC else 1
            results = [evaluate(G, method, stop_condition, seed=42 + r) for r in range(repeats)]
            ok = [r for r in results if r.get("status") == "ok"]
            if not ok:
                print(f"  {method:12s} {results[0].get('status', 'failed')}", flush=True)
                rows.append({"network": name, "n": n, "method": method,
                             "status": results[0].get("status", "failed")})
                continue
            row = {"network": name, "n": n, "method": method, "status": "ok",
                   "rem_num": float(np.mean([r["rem_num"] for r in ok])),
                   "r_auc": float(np.mean([r["r_auc"] for r in ok])),
                   "auc_to_threshold": float(np.mean([r["auc_to_threshold"] for r in ok])),
                   "time_s": float(np.mean([r["time_s"] for r in ok]))}
            print(f"  {method:12s} rem_num={row['rem_num']:7.1f}  "
                  f"r_auc={row['r_auc']:.4f}  time={row['time_s']:7.2f}s", flush=True)
            rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    summary = (frame[frame.status == "ok"]
               .groupby("method")[["rem_num", "r_auc", "time_s"]].mean()
               .sort_values("r_auc"))
    print("\n=== mean over graphs (lower r_auc / rem_num is better) ===")
    print(summary.round(4).to_string())
    print(f"\nsaved {args.out}")
    Path(args.out).with_suffix(".json").write_text(
        json.dumps(summary.round(6).to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
