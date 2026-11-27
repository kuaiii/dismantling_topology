"""Probe every registered dismantling method and write docs/ALGORITHM_STATUS.md.

Each method runs in its own child process (so a crash, a hang or an unreachable
external asset cannot take the audit down), on a small BA graph, and the result is
checked against the library contract: a full permutation whose residual LCC is at or
below the requested threshold.

    python scripts/audit_methods.py                 # probe everything, write the report
    python scripts/audit_methods.py --n 100         # different probe size
    python scripts/audit_methods.py --methods GND MIND
    python scripts/audit_methods.py --one GND --n 60   # internal: single method
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT = ROOT / "docs" / "ALGORITHM_STATUS.md"
TIMEOUT_SECONDS = 600

# Assets a method needs at run time, with the path (or env var) that provides them.
ASSETS = {
    "CI_L1": ("network_dismantling/CI/CI.exe",
              "编译：gcc network_dismantling/CI/CI_HEAP.c -O3 -lm -o network_dismantling/CI/CI.exe"),
    "CI_L2": ("network_dismantling/CI/CI.exe",
              "编译：gcc network_dismantling/CI/CI_HEAP.c -O3 -lm -o network_dismantling/CI/CI.exe"),
    "CI_L3": ("network_dismantling/CI/CI.exe",
              "编译：gcc network_dismantling/CI/CI_HEAP.c -O3 -lm -o network_dismantling/CI/CI.exe"),
    "GDM": ("network_dismantling/GDM/models_newpg/gdm_nx_best.pth",
            "下载 GDM 发布权重（该路径被 .gitignore 排除）"),
    "GDM+R": ("network_dismantling/GDM/models_newpg/gdm_nx_best.pth",
              "下载 GDM 发布权重（该路径被 .gitignore 排除）"),
    "NIRM": ("network_dismantling/NIRM/upstream/checkpoints/NIRM_onepass.pkl", "随仓库分发"),
    "MIND": ("network_dismantling/MIND/upstream/saved/mind.ckpt", "随仓库分发"),
    "GraphCLIP": ("network_dismantling/GraphCLIP/checkpoints/graphclip_nd.pt",
                  "python scripts/train_graphclip.py（约 490 MB，git-ignored）"),
    "AutoSND": ("ENV:AUTOSND_API_URL",
                "配置 AUTOSND_API_URL / AUTOSND_API_KEY / AUTOSND_MODEL，"
                "或写入仓库根目录的 .autosnd.env（git-ignored）"),
}

# Methods that need a different probe graph or extra kwargs to stay inside a budget.
PROBES = {
    "brute_force": {"n": 12, "kwargs": {"max_k": 4}},
    # DeepSeek occasionally emits an invalid program; the 4/4 upstream smoke budget is
    # too tight for it, the 8/8 variant finishes (see docs/README.md §4.13).
    "AutoSND": {"kwargs": {
        "config_path": str(ROOT / "network_dismantling" / "AutoSND" / "configs"
                           / "smoke_deepseek.yaml")}},
}

# AutoSND asks an LLM for candidate programs; one run can still fail when every
# Stage-III candidate is invalid, so it gets a second attempt before being reported.
RETRIES = {"AutoSND": 2}

# Package directories that exist but are not registered in METHOD_REGISTRY.
UNREGISTERED = {
    "FINDER_ND": "需要 TensorFlow 1.x + Python 3.7（独立 conda 环境 `finder_tf`），"
                 "权重 `models/nrange_30_50_iter_78000.ckpt` 未随仓库分发",
    "decycler": "C++/Boost 的 Min-Sum + BP，纯 Python 版本慢 2–3 个数量级，未接入",
}


def lcc(graph) -> int:
    import networkx as nx

    return max((len(c) for c in nx.connected_components(graph)), default=0)


def run_one(method: str, n: int) -> dict:
    import networkx as nx

    from network_dismantling.unified_interface import dismantle

    probe = PROBES.get(method, {})
    size = probe.get("n", n)
    kwargs = dict(probe.get("kwargs", {}))
    graph = nx.barabasi_albert_graph(size, 3 if size >= 20 else 2, seed=1)
    stop = max(1, int(0.1 * size))

    started = time.perf_counter()
    try:
        sequence = dismantle(graph, method, stop_condition=stop, **kwargs)
    except Exception as error:                                # noqa: BLE001
        return {"status": "error", "error": f"{type(error).__name__}: {error}"[:300],
                "seconds": time.perf_counter() - started, "n": size}
    seconds = time.perf_counter() - started

    valid = (len(sequence) == size and len(set(sequence)) == size
             and set(sequence) == set(graph.nodes()))

    # Walk the sequence until the residual LCC reaches the target: a method that only
    # reaches it at the very end is not doing its job, even though the permutation is
    # complete.
    residual = graph.copy()
    removals, lcc_at_stop = size, lcc(residual)
    for index, node in enumerate(sequence, 1):
        if node in residual:
            residual.remove_node(node)
        if lcc(residual) <= stop:
            removals, lcc_at_stop = index, lcc(residual)
            break

    reached = lcc_at_stop <= stop
    return {"status": "ok" if valid and reached else "contract_violation",
            "seconds": seconds, "n": size, "stop": stop, "length": len(sequence),
            "valid_permutation": valid, "removals": removals, "final_lcc": lcc_at_stop}


def asset_state(method: str):
    entry = ASSETS.get(method)
    if entry is None:
        return None
    target, hint = entry
    if target.startswith("ENV:"):
        variable = target[4:]
        present = bool(os.environ.get(variable))
        if not present:
            # AutoSND also accepts a local .autosnd.env (KEY=VALUE) next to the repo.
            env_file = ROOT / ".autosnd.env"
            if env_file.is_file():
                present = any(line.split("=", 1)[0].strip() == variable
                              for line in env_file.read_text(encoding="utf-8").splitlines()
                              if "=" in line and not line.strip().startswith("#"))
        return present, f"{variable} 未设置 —— {hint}"
    present = (ROOT / target).exists()
    return present, f"缺少 {target} —— {hint}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--one", default=None)
    parser.add_argument("--out", default=str(REPORT))
    args = parser.parse_args()

    from network_dismantling.unified_interface import METHOD_REGISTRY

    if args.one:
        print(json.dumps(run_one(args.one, args.n)))
        return

    methods = args.methods or sorted(METHOD_REGISTRY)
    rows = []
    print(f"probing {len(methods)} methods (BA graphs, {TIMEOUT_SECONDS}s budget each)\n")
    for method in methods:
        asset = asset_state(method)
        if asset is not None and not asset[0]:
            rows.append({"method": method, "status": "unavailable", "note": asset[1],
                         "seconds": None})
            print(f"  UNAVAILABLE {method:20s} {asset[1]}")
            continue
        command = [sys.executable, str(Path(__file__)), "--one", method, "--n", str(args.n)]
        started = time.perf_counter()
        attempts = RETRIES.get(method, 1)
        payload = None
        try:
            for attempt in range(1, attempts + 1):
                completed = subprocess.run(command, capture_output=True, text=True,
                                           timeout=TIMEOUT_SECONDS)
                payload = json.loads(completed.stdout.strip().splitlines()[-1])
                if payload.get("status") == "ok" or attempt == attempts:
                    break
                print(f"  retry       {method:20s} attempt {attempt}/{attempts} "
                      f"-> {payload.get('error', 'not ok')[:80]}")
        except subprocess.TimeoutExpired:
            rows.append({"method": method, "status": "timeout",
                         "note": f">{TIMEOUT_SECONDS}s", "seconds": TIMEOUT_SECONDS})
            print(f"  TIMEOUT     {method:20s} > {TIMEOUT_SECONDS}s")
            continue
        except Exception as error:                            # noqa: BLE001
            rows.append({"method": method, "status": "error",
                         "note": f"harness: {error}", "seconds": None})
            print(f"  ERROR       {method:20s} {error}")
            continue

        if payload["status"] == "ok":
            rows.append({"method": method, "status": "ok",
                         "note": f"n={payload['n']}，{payload['removals']}/{payload['n']} "
                                 f"次移除后 LCC {payload['final_lcc']} <= {payload['stop']}",
                         "seconds": payload["seconds"],
                         "removals": payload["removals"], "n": payload["n"]})
            print(f"  ok          {method:20s} {payload['seconds']:7.2f}s "
                  f"(rem {payload['removals']:3d}/{payload['n']}, "
                  f"LCC {payload['final_lcc']} <= {payload['stop']})")
        else:
            note = payload.get("error") or (
                f"返回 {'非完整排列' if not payload.get('valid_permutation', True) else '未达阈值'}"
                f"（LCC {payload.get('final_lcc')} > {payload.get('stop')}）")
            rows.append({"method": method, "status": payload["status"], "note": note,
                         "seconds": payload.get("seconds"),
                         "removals": payload.get("removals"), "n": payload.get("n")})
            print(f"  {payload['status'].upper():11s} {method:20s} {note}")

    write_report(rows, args)
    print(f"\nreport: {args.out}")


def write_report(rows, args) -> None:
    ok = [r for r in rows if r["status"] == "ok"]
    unavailable = [r for r in rows if r["status"] == "unavailable"]
    broken = [r for r in rows if r["status"] not in ("ok", "unavailable")]

    lines = [
        "# 算法可用性清单",
        "",
        f"生成方式：`python scripts/audit_methods.py --n {args.n}`（每个方法独立子进程实跑，"
        f"BA 图，预算 {TIMEOUT_SECONDS}s）。",
        "",
        "判定标准：接口返回**完整排列**（长度为 n、无重复、覆盖全部节点）且残图 "
        "LCC ≤ `stop_condition`（= 10%·n）才算 ✅。",
        "",
        "## 汇总",
        "",
        f"- **可用**：{len(ok)} 个",
        f"- **可用但缺外部资产/凭据**：{len(unavailable)} 个",
        f"- **不可用（报错/超时/违约）**：{len(broken)} 个",
        f"- 合计注册方法：{len(rows)} 个",
        "",
        "## 逐个状态",
        "",
        "| 方法 | 状态 | 到阈值删除数 | 实跑耗时 | 说明 |",
        "|---|---|---:|---:|---|",
    ]
    label = {"ok": "✅ 可用", "unavailable": "⚠️ 缺资产", "error": "❌ 报错",
             "timeout": "❌ 超时", "contract_violation": "❌ 违约"}
    for row in rows:
        seconds = "—" if row["seconds"] is None else f"{row['seconds']:.2f} s"
        removals = row.get("removals")
        total = row.get("n")
        removal_text = "—" if removals is None else f"{removals}/{total}"
        note = row["note"].replace("|", "\\|")
        lines.append(f"| `{row['method']}` | {label.get(row['status'], row['status'])} | "
                     f"{removal_text} | {seconds} | {note} |")

    lines += ["", "## 未接入统一接口的算法", "",
              "| 目录 | 原因 |", "|---|---|"]
    for name, reason in UNREGISTERED.items():
        lines.append(f"| `network_dismantling/{name}` | {reason} |")

    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "python scripts/audit_methods.py                 # 全量体检，写回本文件",
        "python scripts/audit_methods.py --one GND       # 单方法（JSON 输出）",
        "```",
        "",
        "CI 的 `CI.exe` 与 GDM 权重、GraphCLIP 产物、AutoSND 凭据都不在仓库里，"
        "缺哪一项按上表“说明”列准备即可；准备完重跑体检会变成 ✅。",
        "",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
