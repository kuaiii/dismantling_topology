"""Build the GraphCLIP read-out artifact used by ``dismantle(G, "GraphCLIP")``.

GraphCLIP (WWW 2025) ships no intervention head and its released checkpoint is
Google-Drive-only, trained on text-attributed citation graphs. This script
therefore pretrains GraphCLIP's own objective (released architecture + loss, frozen
MiniLM text tower) on a deterministic synthetic pool and fits a ridge read-out to a
radius-2 collective-influence target — the configuration documented in
``network_dismantling/GraphCLIP/graphclip_nx.py``.

Usage
-----
    python scripts/train_graphclip.py                      # defaults: 12 graphs, 3 epochs
    python scripts/train_graphclip.py --epochs 5 --pool 24 --device cuda

The artifact lands in ``network_dismantling/GraphCLIP/checkpoints/graphclip_nd.pt``
(git-ignored). Requires ``transformers`` and torch/torch_geometric/torch_scatter.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from network_dismantling.GraphCLIP import graphclip_train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=12, help="number of synthetic pool graphs")
    parser.add_argument("--n-min", type=int, default=100, dest="n_min")
    parser.add_argument("--n-max", type=int, default=200, dest="n_max")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--walk-length", type=int, default=32, dest="walk_length")
    parser.add_argument("--restart", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="artifact path override")
    args = parser.parse_args()

    summary = graphclip_train(args.out, pool_size=args.pool, n_min=args.n_min,
                              n_max=args.n_max, epochs=args.epochs,
                              batch_size=args.batch_size, lr=args.lr,
                              walk_length=args.walk_length, restart=args.restart,
                              seed=args.seed, device=args.device)
    print("artifact:", summary["checkpoint"])
    print("read-out train R2:", round(summary["train_r2"], 4))
    print("loss history:", summary["history"])


if __name__ == "__main__":
    main()
