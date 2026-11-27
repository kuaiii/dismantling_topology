# 算法支持状态汇总

## 环境
- **OS**: Windows 10/11 (原生)
- **Python**: 3.10 (conda 环境 `kanResilience`)
- **缺失包**: `graph_tool` (Windows 原生不可安装)、`Cython`、`TensorFlow 1.x`

---

## ✅ 已注册到统一接口的算法（25 个）

| 类别 | 方法名 | 实现方式 |
|------|--------|----------|
| **启发式** | `degree`, `pagerank`, `betweenness`, `eigenvector`, `random` | networkx 中心性 + 静态排序 |
| **暴力搜索** | `brute_force` | 小网络枚举 |
| **纠缠类** | `entanglement_small`, `entanglement_mid`, `entanglement_large` | networkx 谱计算 |
| **顶点纠缠** | `vertex_entanglement` | numpy 谱计算 |
| **集体影响** | `CI_L1`, `CI_L2`, `CI_L3` | 源码 `CI_HEAP.c` 随仓库；用 `python scripts/build_ci.py` 编译 `CI.exe`（二进制被 `*.exe` 规则排除） |
| **CoreHD** | `CoreHD` | ✅ Python 重构（2-core + tree breaking + 贪心回插） |
| **GND / EGND** | `GND`, `EGND` | ✅ Python 重构（谱二分 + 割边顶点覆盖；2026-11 把覆盖改为堆式贪心，n=1000 从卡死降到 0.3 s） |
| **EI** | `EI_s1`, `EI_s2` | ✅ Python 重构（有效度 + 前向构建保留集 + DSU；2026-11 修复了不收敛的循环与结果重排） |
| **GDM / GDM+R** | `GDM`, `GDM+R` | ✅ 模型源码 `GDM/models/` 已入库；权重 `gdm_nx_best.pth`（34 KB）从 HF 数据集下载 |
| **NIRM**（CIKM 2022） | `NIRM` | ✅ 官方源码 + 发布 checkpoint（24 KB，随库分发） |
| **MIND**（AAAI-26） | `MIND` | ✅ 官方源码 + 发布 checkpoint（随库分发） |
| **TAD**（Nat. Commun. 2026） | `TAD` | ✅ 本库重实现，与官方曲线逐点一致 |
| **AutoSND**（2026） | `AutoSND` | ✅ 官方源码 + DeepSeek 后端（`.autosnd.env`），见 `docs/README.md` §4.13 |
| **GraphCLIP**（WWW 2025） | `GraphCLIP` | ✅ 官方模型 + 本库自训练读数（`scripts/train_graphclip.py`） |

> 2026-11 全量体检（`python scripts/audit_methods.py`）结果：**25/25 可用、0 缺资产、0 失败**。
> 明细见 `docs/ALGORITHM_STATUS.md`。

---

## ⚠️ 需要一次性准备的资产（不影响“可用”判定）

| 方法 | 需要什么 | 怎么办 |
|------|--------|--------|
| `CI_L1/L2/L3` | `network_dismantling/CI/CI.exe`（二进制被 `.gitignore` 的 `*.exe` 排除） | `python scripts/build_ci.py`（源码 `CI_HEAP.c` 随仓库；本机已编好） |
| `GDM`, `GDM+R` | `network_dismantling/GDM/models_newpg/gdm_nx_best.pth` | 从 Hugging Face `huzhzh/Network_datasets` 的 `gdm/gdm_nx_best.pth` 下载（国内用 `hf-mirror.com`） |
| `GraphCLIP` | `network_dismantling/GraphCLIP/checkpoints/graphclip_nd.pt`（~490 MB，git-ignored） | `python scripts/train_graphclip.py` |
| `AutoSND` | LLM 凭据 | 写入仓库根目录 `.autosnd.env`（git-ignored）或用环境变量；Windows 下须在 `if __name__ == "__main__":` 内调用 |

---

## ❌ 暂不支持

| 算法 | 原因 |
|------|------|
| **FINDER_ND** | 依赖 TensorFlow 1.x，Python 3.10 无法安装。已有独立的 Python 3.7 + TF1.x 环境方案（见 `docs/README.md` §4.10）。 |
| **decycler** (Min-Sum + BP) | 官方为 C++/Boost；纯 Python 实现功能可行但慢 2–3 个数量级。 |
| **MultiDismantler** (Nat. Mach. Intell. 2025) | 面向多层/相互依赖网络；本库为单层图。 |

---

## 使用方式

```python
from network_dismantling.unified_interface import dismantle, METHOD_REGISTRY
import networkx as nx

print(sorted(METHOD_REGISTRY))          # 24 个方法

G = nx.barabasi_albert_graph(200, 3, seed=42)

seq = dismantle(G, method="CoreHD", stop_condition=5)
seq = dismantle(G, method="MIND", stop_condition=5)                    # AAAI-26
seq = dismantle(G, method="TAD", stop_condition=5)                     # Nat. Commun. 2026
seq = dismantle(G, method="GraphCLIP", stop_condition=5)               # WWW 2025
seq = dismantle(G, method="AutoSND", stop_condition=5)                 # 需 LLM API
```

所有方法统一返回 `List[int]`：长度为 |V|、按拆解优先级排序的完整排列。
