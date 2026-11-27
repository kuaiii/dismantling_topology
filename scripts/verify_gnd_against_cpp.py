"""Verify the Python GND port against the authors' C++ program (GND.cpp).

The C++ program needs Boost.Program_options. Point the script at a Boost tree with
``--boost`` (or the ``BOOST_ROOT`` environment variable); the tree must contain the
headers at ``<boost>/boost/...`` and a built ``libboost_program_options``:

    b2 --with-program_options toolset=gcc link=static runtime-link=static release

The two implementations are compared on the same graphs by dismantling performance,
not by identical node order: the C++ power iteration starts from a ``std::mt19937``
draw with ``SEED = 1`` while the port uses numpy's generator, so the partitions
differ. What must match is the thing GND promises — how many nodes have to be removed
to push the GCC under the target, and that the residual really is under the target.

Usage
-----
    python scripts/verify_gnd_against_cpp.py --boost D:/tools/boost_1_85_0
    python scripts/verify_gnd_against_cpp.py --gpp "D:/mingw64/bin/g++.exe" --boost ...
    python scripts/verify_gnd_against_cpp.py --keep-work
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from network_dismantling.GND.gnd_nx import gnd_dismantle  # noqa: E402

DATA = ROOT / "dataset" / "data" / "raw" / "train"
SOURCE = ROOT / "network_dismantling" / "GND" / "GND.cpp"


def find_gpp(explicit):
    for candidate in filter(None, (explicit, shutil.which("g++"),
                                   r"D:\Program Files (x86)\mingw64\bin\g++.exe",
                                   r"C:\msys64\mingw64\bin\g++.exe")):
        if Path(candidate).exists():
            return str(candidate)
    return None


def find_boost(explicit):
    candidates = [explicit, os.environ.get("BOOST_ROOT"), os.environ.get("BOOST_DIR"),
                  r"E:\tools\boost_1_85_0", r"D:\tools\boost_1_85_0"]
    for candidate in filter(None, candidates):
        root = Path(candidate)
        if (root / "boost" / "program_options.hpp").is_file():
            return root
    return None


def find_program_options_lib(root: Path):
    """Pick the 64-bit static program_options archive produced by b2."""
    candidates = []
    for pattern in ("stage/lib/*program_options*", "lib/*program_options*",
                    "bin.v2/**/*program_options*"):
        for path in root.glob(pattern):
            if path.suffix in (".a", ".dll.a", ".lib"):
                candidates.append(path)
    if not candidates:
        return None
    def rank(path: Path):
        name = path.name.lower()
        return (("x64" in name or "64" in name) and "x32" not in name,
                "-mt-s-" in name, path.stat().st_size)
    return sorted(candidates, key=rank, reverse=True)[0]


def compile_cpp(gpp: str, boost: Path, work: Path) -> Path:
    exe = work / "GND_official.exe"
    include = boost
    libraries = []
    lib = find_program_options_lib(boost)
    if lib is not None:
        libraries = [str(lib)]
        lib_dir = []
    else:
        lib_dir = [f"-L{boost / 'stage' / 'lib'}", f"-L{boost / 'lib'}"]
        libraries = ["-lboost_program_options"]
    command = ([gpp, "-O2", "-std=gnu++17", "-w", f"-I{include}",
                str(SOURCE), "-o", str(exe)] + lib_dir + libraries)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("g++ failed:\n" + result.stderr[-2000:])
    return exe


def write_net(G: nx.Graph, path: Path) -> dict:
    """GND.cpp expects 1-based node ids, one edge per line, no header."""
    pos = {v: i for i, v in enumerate(G.nodes())}
    with path.open("w", encoding="utf-8") as handle:
        for u, v in G.edges():
            handle.write(f"{pos[u] + 1} {pos[v] + 1}\n")
    return pos


def run_cpp(exe: Path, G: nx.Graph, target: int, work: Path, tag: str,
            strategy: int = 3):
    net, out = work / f"{tag}.net", work / f"{tag}.ids"
    pos = write_net(G, net)
    result = subprocess.run([str(exe), "--NetworkFile", str(net),
                             "--NodeNum", str(G.number_of_nodes()),
                             "--IDFile", str(out),
                             "--TargetSize", str(target),
                             "--RemoveStrategy", str(strategy)],
                            capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError(f"GND.cpp failed ({result.returncode}): "
                           f"{result.stderr[-400:]}{result.stdout[-400:]}")
    removed = [int(line) - 1 for line in out.read_text(encoding="utf-8").split()
               if line.strip()]
    reverse = {i: v for v, i in pos.items()}
    return [reverse[i] for i in removed]


def lcc(graph: nx.Graph) -> int:
    return max((len(c) for c in nx.connected_components(graph)), default=0)


def prefix_to_threshold(G: nx.Graph, sequence, threshold: int):
    residual = G.copy()
    for index, node in enumerate(sequence, 1):
        if node in residual:
            residual.remove_node(node)
        if lcc(residual) <= threshold:
            return index, lcc(residual)
    return len(sequence), lcc(residual)


def relabel(G: nx.Graph) -> nx.Graph:
    return nx.relabel_nodes(nx.Graph(G),
                            {v: i for i, v in enumerate(sorted(G.nodes(), key=str))})


def benchmark_graphs() -> dict:
    graphs = {
        "BA100": nx.barabasi_albert_graph(100, 3, seed=2),
        "BA200": nx.barabasi_albert_graph(200, 3, seed=7),
        "BA500": nx.barabasi_albert_graph(500, 3, seed=7),
        "WS100": nx.watts_strogatz_graph(100, 6, 0.1, seed=3),
        "ER120": nx.gnp_random_graph(120, 0.04, seed=4),
        "ER200": nx.gnp_random_graph(200, 0.03, seed=5),
    }
    for name in ("Aarnet", "Abilene", "Aconet", "Geant2012", "AttMpls"):
        path = DATA / f"{name}.gml"
        if not path.is_file():
            continue
        try:
            graphs[name] = relabel(nx.read_gml(path))
        except Exception as error:                       # noqa: BLE001 - malformed GML
            print(f"skipping {name}: {type(error).__name__}: {error}")
    cleaned = {}
    for name, graph in graphs.items():
        if nx.number_connected_components(graph) > 1:
            graph = relabel(graph.subgraph(max(nx.connected_components(graph),
                                               key=len)).copy())
        cleaned[name] = graph
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpp", default=None)
    parser.add_argument("--boost", default=None)
    parser.add_argument("--keep-work", action="store_true", dest="keep_work")
    args = parser.parse_args()

    gpp = find_gpp(args.gpp)
    if gpp is None:
        raise SystemExit("no C++ compiler found; pass --gpp or put g++ on PATH")
    boost = find_boost(args.boost)
    if boost is None:
        raise SystemExit("Boost not found; pass --boost <tree with boost/program_options.hpp>")

    work = Path(tempfile.mkdtemp(prefix="gnd_cpp_"))
    try:
        print(f"compiler: {gpp}\nboost: {boost}")
        exe = compile_cpp(gpp, boost, work)
        print(f"binary: {exe}\n")
        header = (f"{'graph':10s} {'n':>4s} {'target':>6s} | {'official':>18s} | "
                  f"{'python':>18s} | ratio")
        print(header)
        ratios = []
        for name, G in benchmark_graphs().items():
            n = G.number_of_nodes()
            target = max(1, int(0.1 * n))
            official = run_cpp(exe, G, target, work, f"o_{name}")
            ours = gnd_dismantle(G, stop_condition=target, remove_strategy=3, seed=1)
            off_rem, off_lcc = prefix_to_threshold(G, official, target)
            our_rem, our_lcc = prefix_to_threshold(G, ours, target)
            ratio = our_rem / off_rem if off_rem else float("nan")
            ratios.append(ratio)
            overlap = len(set(official[:off_rem]) & set(ours[:our_rem]))
            off_flag = "" if off_lcc <= target else "!"
            our_flag = "" if our_lcc <= target else "!"
            print(f"{name:10s} {n:4d} {target:6d} | "
                  f"rem={off_rem:4d} lcc={off_lcc:3d}{off_flag:1s} | "
                  f"rem={our_rem:4d} lcc={our_lcc:3d}{our_flag:1s} | {ratio:5.2f} "
                  f"(overlap {overlap:3d})")
        if ratios:
            mean_ratio = sum(ratios) / len(ratios)
            print(f"\nmean python/official removals = {mean_ratio:.2f} "
                  f"(1.00 = identical effort)")
            print("'!' marks a run whose sequence ended above the target.")
    finally:
        if args.keep_work:
            print(f"work copy kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
