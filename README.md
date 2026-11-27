# Network Dismantling Library (dismantling_topology)

A unified, reproducible collection of **network dismantling** algorithms: classical
heuristics, spectral and message-passing solvers, and the 2025–2026 learning /
LLM-based methods. Every method is called through one interface and returns a node
removal sequence:

```python
import networkx as nx
from network_dismantling.unified_interface import dismantle, METHOD_REGISTRY

G = nx.barabasi_albert_graph(500, 3, seed=42)
order = dismantle(G, method="MIND", stop_condition=10)   # full permutation, LCC <= 10
```

## Methods (25 registered)

| Group | Methods | Source |
|---|---|---|
| Static centralities | `degree`, `pagerank`, `betweenness`, `eigenvector`, `random` | classical |
| Exact | `brute_force` | — |
| Multiscale entanglement | `entanglement_small`, `entanglement_mid`, `entanglement_large`, `vertex_entanglement` | Commun. Phys. 2021 |
| Collective influence | `CI_L1`, `CI_L2`, `CI_L3` | Nature 2015 |
| Core / decycling | `CoreHD` | Sci. Rep. 2016 |
| Spectral | `GND`, `EGND` | Nat. Commun. 2018 / PRE 2019 |
| Explosive immunization | `EI_s1`, `EI_s2` | PRE 2017 |
| Supervised GNN | `GDM`, `GDM+R`, `NIRM` | PNAS 2020 / **CIKM 2022** |
| Reinforcement learning | `MIND` | **AAAI 2026 (oral)** |
| Directed / trophic | `TAD` | **Nat. Commun. 2026** |
| LLM heuristic search | `AutoSND` | **2026** |
| Graph foundation model | `GraphCLIP` | **WWW 2025** |

Details, equations, cost and caveats: [`docs/README.md`](docs/README.md) and the
2026 additions in [`docs/LATEST_METHODS_2026.md`](docs/LATEST_METHODS_2026.md).

## Install

```bash
pip install -r requirements.txt      # CPU wheels for torch/PyG
```

Everything except `MIND`, `NIRM` and `GraphCLIP` runs on CPU with `networkx` + `scipy`.
`NIRM` and `MIND` need `torch`, `torch-geometric`, `torch-scatter` (`MIND` also `igraph`);
`GraphCLIP` needs `transformers` for **training** only.

## Quick start

```bash
python example.py                                     # one method, one graph
python scripts/compare_methods_v2.py                  # classic head-to-head table
python scripts/benchmark_latest.py --max-n 500        # the 2026 additions
python scripts/benchmark_tad_directed.py --n 1000     # TAD on directed networks
python scripts/train_graphclip.py                     # build the GraphCLIP read-out
```

## Environment constraints

* `MIND` ships its released checkpoint (`network_dismantling/MIND/upstream/saved/mind.ckpt`),
  so nothing is downloaded at run time.
* `AutoSND` performs a **fresh LLM search per call** and needs
  `AUTOSND_API_URL` / `AUTOSND_API_KEY` / `AUTOSND_MODEL`. On Windows, call it from a
  script guarded by `if __name__ == "__main__":` (its candidate sandbox uses
  `multiprocessing` "spawn").
* `GraphCLIP`'s authors' checkpoint is Drive-only and has no intervention head; this
  library pretrains GraphCLIP's objective on its own graphs and fits a read-out —
  see [`docs/LATEST_METHODS_2026.md`](docs/LATEST_METHODS_2026.md) §4.

## Repository layout

```
network_dismantling/     # all algorithms + unified_interface.py (METHOD_REGISTRY)
  TAD/  MIND/  GraphCLIP/  AutoSND/  NIRM/  CI/  CoreHD/  GND/  EI/  GDM/  heuristics/ ...
dataset/                 # ~190 real communication / infrastructure topologies (GML)
docs/                    # usage guide, algorithm notes, benchmark outputs
scripts/                 # benchmarks and training utilities
```

## Citation

Each algorithm keeps its own citation in `docs/README.md` §8 and in the docstring of
its module. Cite the corresponding original paper when using a method; cite this
library for the unified protocol (LCC-based stopping rule, degree-fill completion,
identical graph standardisation).
