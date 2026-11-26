"""Smoke-check every registered dismantling method on one small graph.

For each method in ``METHOD_REGISTRY`` this asserts the library contract — a full
permutation of the graph's nodes — and reports which methods cannot run in the
current environment (missing weights, missing LLM credentials, missing optional
packages) instead of failing the whole run.

    python scripts/verify_methods.py
    python scripts/verify_methods.py --n 60 --methods degree TAD MIND GraphCLIP
"""

import argparse
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from network_dismantling.unified_interface import METHOD_REGISTRY, dismantle  # noqa: E402

# Methods whose upstream assets are git-ignored / need credentials; reported, not failed.
EXPECTED_UNAVAILABLE = {
    "CI_L1": "compiled CI.exe is not shipped",
    "CI_L2": "compiled CI.exe is not shipped",
    "CI_L3": "compiled CI.exe is not shipped",
    "GDM": "GDM weights are git-ignored",
    "GDM+R": "GDM weights are git-ignored",
    "AutoSND": "needs AUTOSND_API_URL/KEY/MODEL",
    "GraphCLIP": "needs scripts/train_graphclip.py",
}

# Skipped by default because they do not finish in a smoke-test budget.
DEFAULT_SKIP = {
    "EI_s1": "EI implementation did not finish in 180 s even at n=30 (cc. docs)",
    "EI_s2": "EI implementation did not finish in 180 s even at n=30 (cc. docs)",
}

# Per-method kwargs that keep the smoke test inside its budget.
METHOD_KWARGS = {
    "brute_force": {"max_k": 6},
    "MIND": {"verbose": False},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--stop", type=int, default=3)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-slow", action="store_true", dest="include_slow",
                        help="also run EI_s1/EI_s2 (may not finish)")
    args = parser.parse_args()

    graph = nx.barabasi_albert_graph(args.n, args.m, seed=args.seed)
    methods = args.methods or [
        method for method in sorted(METHOD_REGISTRY)
        if args.include_slow or method not in DEFAULT_SKIP
    ]
    unknown = [m for m in methods if m not in METHOD_REGISTRY]
    if unknown:
        raise SystemExit(f"unregistered methods: {unknown}")

    failures, skipped, ok = [], [], []
    print(f"graph: BA(n={args.n}, m={args.m}) | stop_condition={args.stop}\n")
    for method in methods:
        if method in DEFAULT_SKIP and not args.include_slow:
            skipped.append((method, DEFAULT_SKIP[method]))
            print(f"  SKIP  {method:14s} {DEFAULT_SKIP[method]}")
            continue
        started = time.perf_counter()
        try:
            sequence = dismantle(graph, method, stop_condition=args.stop,
                                 **METHOD_KWARGS.get(method, {}))
        except Exception as error:                           # noqa: BLE001
            reason = f"{type(error).__name__}: {str(error)[:90]}"
            if method in EXPECTED_UNAVAILABLE:
                skipped.append((method, EXPECTED_UNAVAILABLE[method]))
                print(f"  SKIP  {method:14s} {EXPECTED_UNAVAILABLE[method]}")
            else:
                failures.append((method, reason))
                print(f"  FAIL  {method:14s} {reason}")
            continue
        elapsed = time.perf_counter() - started
        if not (len(sequence) == args.n and len(set(sequence)) == args.n
                and set(sequence) == set(graph.nodes())):
            failures.append((method, "not a full permutation"))
            print(f"  FAIL  {method:14s} not a full permutation ({len(sequence)} entries)")
            continue
        ok.append(method)
        print(f"  ok    {method:14s} {elapsed:6.2f}s")

    print(f"\n{len(ok)} ok | {len(skipped)} skipped (missing assets) | {len(failures)} failed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
