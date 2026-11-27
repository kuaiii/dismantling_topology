"""Collective Influence (CI) dismantler — networkx wrapper.

Reference:
> Morone, F., Min, B., Bo, L., Mari, R., Makse, H.A. Collective Influence Algorithm
> to find influencers via optimal percolation in massively large social media.
> Scientific Reports 6, 30062 (2016). DOI: 10.1038/srep30062

Calls the compiled ``CI.exe`` (build it with ``python scripts/build_ci.py``; the
binary is git-ignored by the ``*.exe`` rule). ``CI.exe`` reads an adjacency list and
writes one ``<step> <node>`` line per influencer.

The scratch files live next to ``CI.exe`` rather than in the system temp directory:
``CI.exe`` opens its own output path, and on this project's Windows sandbox a child
process that may not write into ``%TEMP%`` fails that ``fopen`` **silently** (the
program never checks the handle). The wrapper then read an empty file, returned an
empty sequence, and the unified interface padded it by degree — CI silently degraded
to ``degree``. The wrapper now fails loudly in that case.
"""
import shutil
import tempfile
from pathlib import Path
from typing import List

import networkx as nx

CI_EXE = Path(__file__).parent / "CI.exe"


def ci_dismantle_nx(G: nx.Graph, l: int = 2, stop_condition: int = 1) -> List[int]:
    """Run the CI dismantler on a networkx graph; returns nodes in removal order.

    The list covers the nodes CI selects until the largest component is at or below
    ``stop_condition``; callers that need a full permutation pad the tail themselves.
    """
    if not CI_EXE.exists():
        raise FileNotFoundError(
            f"CI.exe not found at {CI_EXE}. Build it with scripts/build_ci.py "
            "(it is git-ignored because of the *.exe rule)."
        )

    mapping = {node: i for i, node in enumerate(G.nodes())}
    reverse_mapping = {i: node for node, i in mapping.items()}
    G = nx.relabel_nodes(G, mapping)

    workdir = Path(tempfile.mkdtemp(prefix="ci_", dir=str(CI_EXE.parent)))
    network_path = workdir / "network.txt"
    output_path = workdir / "influencers.txt"
    try:
        with open(network_path, "w") as handle:
            for node in sorted(G.nodes()):
                neighbours = sorted(G.neighbors(node))
                # CI expects 1-indexed node IDs
                handle.write(f"{node + 1}"
                             + "".join(f" {nb + 1}" for nb in neighbours) + "\n")

        import subprocess
        result = subprocess.run(
            [str(CI_EXE), str(network_path), str(l), str(stop_condition), str(output_path)],
            capture_output=True, text=True, cwd=str(workdir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"CI.exe failed ({result.returncode}): {result.stderr[-400:]}")
        if not output_path.exists():
            raise RuntimeError(
                f"CI.exe reported success but wrote no output file ({output_path}); "
                f"stdout tail: {result.stdout[-300:]!r}"
            )

        nodes: List[int] = []
        with open(output_path, "r") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) >= 2:
                    nodes.append(int(parts[1]) - 1)  # back to 0-indexed
        if not nodes:
            raise RuntimeError(
                "CI.exe produced an empty influencer list; refusing to return a "
                "degree-padded sequence."
            )
        return [reverse_mapping[node] for node in nodes]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
