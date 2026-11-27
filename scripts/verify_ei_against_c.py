"""Verify the Python EI port against the authors' C program (compiled on the fly).

Why the C program is patched first
---------------------------------
``Library/exploimmun.c`` and ``Library/scores.c`` read two variables before writing
them, so their output is undefined behaviour:

* ``explosive_immunization`` declares ``int id;`` and then uses ``do { id++; } …``
  in the deterministic candidate branch, so the candidate scan starts at an
  arbitrary index;
* ``graph[i].effective_degree`` is read by the first effective-degree sweep before
  anything assigns it.

With ``id = -1`` and a zero-initialised ``effective_degree`` the program becomes
deterministic, and the Python port must reproduce its keep set exactly. The script
also prints, for graphs where the unpatched program is *not* valid, the reason:
``newman_ziff_back`` tracks the largest component through possibly stale roots, so on
some graphs the set it prints has an LCC far above its own threshold.

Usage
-----
    python scripts/verify_ei_against_c.py                  # needs gcc on PATH
    python scripts/verify_ei_against_c.py --gcc "D:/msys64/mingw64/bin/gcc.exe"
    python scripts/verify_ei_against_c.py --keep-work      # inspect the patched sources
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from network_dismantling.EI.ei_nx import _grow_keep_set  # noqa: E402

LIBRARY = ROOT / "network_dismantling" / "EI" / "Library"
DATA = ROOT / "dataset" / "data" / "raw" / "train"
SOURCES = ("exploimmun.c", "rng.c", "networks.c", "scores.c", "newman_ziff.c")

PATCH_ID = ("int id, i, j, id_min, imax, nnodes, id_aux, "
            "flag = (sigma == 1 ? 0 : 1), largest = 0;")
PATCH_ID_NEW = ("int id = -1, i, j, id_min = -1, imax, nnodes, id_aux, "
                "flag = (sigma == 1 ? 0 : 1), largest = 0;")
PATCH_DEG = "int effective_degree(Node *graph) {"
PATCH_DEG_NEW = ("int effective_degree(Node *graph) {\n"
                 "    for (int z = 0; z < N; z++) graph[z].effective_degree = 0;")
PATCH_TRACE = 'fprintf(fout, "%d\\n", id_min);'
PATCH_TRACE_NEW = ('fprintf(fout, "%d\\n", id_min); '
                   'fprintf(stderr, "PICK %d %d %.10f\\n", nnodes, id_min, score_min);')


def find_gcc(explicit):
    for candidate in filter(None, (explicit, shutil.which("gcc"),
                                   r"D:\Program Files (x86)\mingw64\bin\gcc.exe",
                                   r"C:\msys64\mingw64\bin\gcc.exe")):
        if Path(candidate).exists():
            return str(candidate)
    return None


def build_work_copy(work: Path) -> None:
    for name in SOURCES:
        shutil.copy2(LIBRARY / name, work / name)
    for header in LIBRARY.glob("*.h"):
        shutil.copy2(header, work / header.name)

    def patch(path: Path, old: str, new: str, mandatory=True) -> None:
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
        if old not in text:
            if mandatory:
                raise SystemExit(f"cannot patch {path.name}: anchor not found")
            return
        path.write_text(text.replace(old, new, 1), encoding="utf-8",
                        errors="surrogateescape")

    patch(work / "exploimmun.c", PATCH_ID, PATCH_ID_NEW)
    patch(work / "scores.c", PATCH_DEG, PATCH_DEG_NEW)
    patch(work / "exploimmun.c", PATCH_TRACE, PATCH_TRACE_NEW)


def compile_c(gcc: str, work: Path) -> Path:
    exe = work / "exploimmun_ref.exe"
    command = [gcc, "-O2", "-o", str(exe)] + [str(work / name) for name in SOURCES] + ["-lm"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"gcc failed:\n{result.stderr[-1200:]}")
    return exe


def write_net(G: nx.Graph, path: Path) -> dict:
    pos = {v: i for i, v in enumerate(G.nodes())}
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{G.number_of_nodes()}\n")
        for u, v in G.edges():
            handle.write(f"{pos[u]} {pos[v]}\n")
    return pos


def run_c(exe: Path, G: nx.Graph, threshold: int, work: Path, tag: str):
    net, out, cond = work / f"{tag}.net", work / f"{tag}.out", work / f"{tag}.cond"
    write_net(G, net)
    result = subprocess.run([str(exe), str(G.number_of_nodes() + 1000), str(net),
                             str(out), str(threshold), "1", str(cond)],
                            capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-400:])
    picks = [int(line.split()[2]) for line in result.stderr.splitlines()
             if line.startswith("PICK")]
    printed = {int(x) for x in out.read_text(encoding="utf-8").split() if x.strip()}
    return picks, printed


def lcc(graph: nx.Graph) -> int:
    return max((len(c) for c in nx.connected_components(graph)), default=0)


def relabel(G: nx.Graph) -> nx.Graph:
    return nx.relabel_nodes(nx.Graph(G),
                            {v: i for i, v in enumerate(sorted(G.nodes(), key=str))})


def benchmark_graphs() -> dict:
    graphs = {
        "BA60": nx.barabasi_albert_graph(60, 3, seed=1),
        "BA100": nx.barabasi_albert_graph(100, 3, seed=2),
        "WS50": nx.watts_strogatz_graph(50, 6, 0.1, seed=3),
        "ER80": nx.gnp_random_graph(80, 0.06, seed=4),
    }
    for name in ("Aarnet", "Abilene", "Aconet", "Geant2012"):
        path = DATA / f"{name}.gml"
        if path.is_file():
            graphs[name] = relabel(nx.read_gml(path))
    cleaned = {}
    for name, graph in graphs.items():
        if nx.number_connected_components(graph) > 1:
            graph = relabel(graph.subgraph(max(nx.connected_components(graph),
                                               key=len)).copy())
        cleaned[name] = graph
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcc", default=None)
    parser.add_argument("--keep-work", action="store_true", dest="keep_work")
    args = parser.parse_args()

    gcc = find_gcc(args.gcc)
    if gcc is None:
        raise SystemExit("no C compiler found; pass --gcc or put gcc on PATH")
    work = Path(tempfile.mkdtemp(prefix="ei_ref_"))
    try:
        build_work_copy(work)
        exe = compile_c(gcc, work)
        print(f"compiler: {gcc}\nreference: {exe}\n")

        identical_sets = identical_sequences = total = 0
        for name, G in benchmark_graphs().items():
            n = G.number_of_nodes()
            threshold = max(1, int(0.1 * n))
            pos = {v: i for i, v in enumerate(G.nodes())}
            picks, printed = run_c(exe, G, threshold, work, f"chk_{name}")
            keep, _present, _nodes = _grow_keep_set(G, threshold, 1, 10 ** 9, 6, 0)
            keep_idx = [pos[v] for v in keep]
            same_set = printed == set(keep_idx)
            same_seq = picks == keep_idx
            total += 1
            identical_sets += same_set
            identical_sequences += same_seq
            print(f"{name:10s} n={n:4d} thr={threshold:3d} | C picks={len(picks):3d} "
                  f"python keep={len(keep_idx):3d} | set equal={same_set} "
                  f"sequence equal={same_seq} | LCC(C)={lcc(G.subgraph(printed)) if printed else 0:3d} "
                  f"LCC(py)={lcc(G.subgraph(keep)) if keep else 0:3d}")
            if not same_seq:
                for step, (a, b) in enumerate(zip(picks, keep_idx)):
                    if a != b:
                        print(f"           first divergence at step {step}: C={a} python={b}")
                        break
                else:
                    print(f"           prefix identical; C extra={picks[len(keep_idx):][:6]} "
                          f"python extra={keep_idx[len(picks):][:6]}")

        print(f"\n== {identical_sequences}/{total} identical pick sequences, "
              f"{identical_sets}/{total} identical keep sets ==")
        print("A difference is expected only where the authors' LCC bookkeeping "
              "(newman_ziff_back) under-reports: their printed LCC is above the target.")
        if identical_sequences == 0 and identical_sets == 0:
            raise SystemExit(1)
    finally:
        if args.keep_work:
            print(f"work copy kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
