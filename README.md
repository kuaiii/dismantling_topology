# Network Dismantling Library (dismantling_topology)

25 network-dismantling algorithms behind one interface. Every method returns a node
removal order, so results are directly comparable across heuristics, spectral
solvers, GNN/RL policies and LLM-driven methods.

```python
import networkx as nx
from network_dismantling.unified_interface import dismantle

G = nx.barabasi_albert_graph(500, 3, seed=42)
order = dismantle(G, method="MIND", stop_condition=10)   # full permutation, LCC <= 10
```

## Algorithms (25)

| Group | Methods | Source |
|---|---|---|
| Static centralities | `degree`, `pagerank`, `betweenness`, `eigenvector`, `random` | classical |
| Exact | `brute_force` | — |
| Entanglement | `entanglement_small`, `entanglement_mid`, `entanglement_large`, `vertex_entanglement` | Commun. Phys. 2021 |
| Collective influence | `CI_L1`, `CI_L2`, `CI_L3` | Nature 2015 |
| Core decycling | `CoreHD` | Sci. Rep. 2016 |
| Spectral | `GND`, `EGND` | Nat. Commun. 2018 / PRE 2019 |
| Explosive immunization | `EI_s1`, `EI_s2` | PRE 2017 |
| Supervised GNN | `GDM`, `GDM+R`, `NIRM` | PNAS 2020 / CIKM 2022 |
| Reinforcement learning | `MIND` | AAAI 2026 (oral) |
| Directed / trophic | `TAD` | Nat. Commun. 2026 |
| LLM heuristic search | `AutoSND` | 2026 |
| Graph foundation model | `GraphCLIP` | WWW 2025 |

## Install

```bash
pip install -r requirements.txt      # CPU wheels for torch/PyG
```

`networkx` + `scipy` cover most methods; `MIND`/`NIRM`/`GraphCLIP` need `torch`,
`torch-geometric`, `torch-scatter` (`MIND` also `igraph`, `GraphCLIP` also
`transformers` for training).

## Quick start

```bash
python example.py                                 # one method, one graph
python scripts/build_ci.py                        # compile CI.exe (binary is git-ignored)
python scripts/audit_methods.py                   # probe all 25 methods -> docs/ALGORITHM_STATUS.md
python scripts/benchmark_latest.py --max-n 500    # head-to-head on the probe set
python scripts/benchmark_tad_directed.py          # TAD on directed networks
```

## Per-method assets

| Method | Needs | How |
|---|---|---|
| `CI_L1/L2/L3` | `network_dismantling/CI/CI.exe` | `python scripts/build_ci.py` |
| `GDM`, `GDM+R` | `GDM/models_newpg/gdm_nx_best.pth` | download from [HF: huzhzh/Network_datasets](https://huggingface.co/datasets/huzhzh/Network_datasets) (`gdm/`), mirror `hf-mirror.com` |
| `AutoSND` | LLM credentials | `cp .autosnd.env.example .autosnd.env` and fill it in (git-ignored); call from an `if __name__ == "__main__":` block on Windows |
| `GraphCLIP` | `GraphCLIP/checkpoints/graphclip_nd.pt` | `python scripts/train_graphclip.py` (model source is vendored, see [`upstream/README.md`](network_dismantling/GraphCLIP/upstream/README.md)) |
| `FINDER` | TensorFlow 1.x + Python 3.7 | separate `finder_tf` env, not registered in the interface |

## Docs

- [`docs/README.md`](docs/README.md) — usage guide, per-algorithm parameters, caveats
- [`docs/LATEST_METHODS_2026.md`](docs/LATEST_METHODS_2026.md) — 2025–2026 methods, benchmarks, BibTeX
- [`docs/ALGORITHM_STATUS.md`](docs/ALGORITHM_STATUS.md) — live availability report (generated)

## Layout

```
network_dismantling/   # algorithms + unified_interface.py (METHOD_REGISTRY)
dataset/               # ~190 real communication/infrastructure topologies (GML)
docs/  scripts/        # documentation, benchmark and utility scripts
```

## Citation

Each algorithm cites its paper in its module docstring and in `docs/README.md` §8;
cite this library for the shared protocol (LCC stopping rule, degree-filled
completion, identical graph standardisation).
