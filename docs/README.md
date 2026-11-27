# 网络拆解算法库使用指南

> 项目仓库：https://github.com/kuaiii/dismantling_topology

---

## 1. 项目概述

本库实现了 **25 种网络拆解（Network Dismantling）算法**，覆盖经典启发式、谱方法、信息论方法、图神经网络（GNN）、强化学习（RL）、有向网络营养级分析、大模型自动启发式搜索与图基础模型八大类。所有算法通过统一接口 `dismantle(G, method, stop_condition)` 调用，输入为 `networkx.Graph`，输出为拆解序列。

### 1.1 算法分类总览

| 类别 | 方法 | 原理简述 |
|------|------|---------|
| **静态启发式** | degree, pagerank, betweenness, eigenvector, random | 基于节点中心性一次性打分，按分数降序移除 |
| **精确解** | brute_force | 枚举小网络的所有节点组合，找最优解 |
| **Collective Influence** | CI_L1, CI_L2, CI_L3 | 考虑 L-hop 邻居影响的节点重要性度量 |
| **核分解** | CoreHD | 2-core 最大度移除 → 大树拆分 → 贪心回插 |
| **谱方法** | GND, EGND | 谱二分 + 贪心顶点覆盖，EGND 多次取最优 |
| **爆炸免疫** | EI_s1, EI_s2 | 有效度数 + DSU + 贪心策略 |
| **信息论/纠缠** | entanglement_small/mid/large, vertex_entanglement | 基于 Shannon 熵的谱计算 |
| **监督 GNN** | GDM, GDM+R, NIRM | GAT 学习节点重要性（GDM 可加重插入）；NIRM 从微型网络训练影响力排序（CIKM'22） |
| **强化学习+GNN** | FINDER | DQN + GraphSAGE，逐步决策移除节点 |
| **强化学习（无手工特征）** | **MIND** | 消息迭代 profile + all-to-one 注意力 + SAC 策略（AAAI-26） |
| **有向网络/营养级** | **TAD** | 营养级 incoherence 中心性，按 NI 分数降序（Nat. Commun. 2026） |
| **大模型自动启发式搜索** | **AutoSND** | LLM 三阶段树搜索生成并筛选拆解程序（2026） |
| **图基础模型（大模型）** | **GraphCLIP** | 文本-图对比预训练 + 节点读数（WWW 2025） |

---

## 2. 环境配置

### 2.1 主环境：`kanResilience`

用于运行除 FINDER 外的所有算法。

```bash
conda activate kanResilience
```

**Python 版本**：3.10.20  
**核心依赖**：

| 包 | 版本 | 用途 |
|----|------|------|
| torch | 2.3.0+cu121 | GDM 的 GAT 模型推理；MIND / GraphCLIP |
| torch_geometric | 2.7.0 | 图神经网络数据结构和层 |
| torch_scatter | 2.1.2+pt23 | MIND 的 scatter 聚合；GraphCLIP 训练 |
| igraph | 1.0.0 | MIND 官方环境（`DismantleEnv`）的图容器 |
| transformers | 4.46.3 | **仅 GraphCLIP 训练**：冻结的 MiniLM 文本塔（torch 2.3 需 ≤4.46） |
| networkx | 3.4.2 | 图数据结构和算法 |
| numpy | 1.26.4 | 数值计算 |
| scipy | 1.15.3 | 稀疏矩阵、谱分解 |
| pandas | 2.3.3 | 数据处理和分析 |

**安装命令**（如需要重建环境）：
```bash
conda create -n kanResilience python=3.10
conda activate kanResilience
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric==2.7.0
pip install networkx==3.4.2 numpy==1.26.4 scipy==1.15.3 pandas==2.3.3
```

### 2.2 FINDER 专用环境：`finder_tf`

用于运行 FINDER 方法（TensorFlow 1.x 依赖）。

```bash
conda activate finder_tf
```

**Python 版本**：3.7.16  
**核心依赖**：

| 包 | 版本 | 用途 |
|----|------|------|
| tensorflow | 1.15.5 | FINDER 的 DQN + GraphSAGE 模型 |
| networkx | 2.6.3 | 图数据结构 |
| numpy | 1.18.5 | 数值计算 |
| protobuf | 3.19.6 | TF 1.x 兼容性（必须 < 3.20） |

**安装命令**：
```bash
conda create -n finder_tf python=3.7
conda activate finder_tf
pip install tensorflow==1.15.5 networkx==2.6.3 numpy==1.18.5
pip install "protobuf<3.20" --force-reinstall
```

### 2.3 外部依赖

| 依赖 | 说明 | 状态 |
|------|------|------|
| `CI.exe` | MinGW 编译的 Collective Influence 可执行文件 | 源码随仓库（`CI_HEAP.c`），用 `python scripts/build_ci.py` 编译；二进制被 `.gitignore` 的 `*.exe` 排除 |
| `graph_tool` | 原 FINDER 代码依赖 | ❌ Windows 不可用，已用纯 Python 替代 |
| Cython/C++ | 原 FINDER 的 Cython 扩展 | ❌ Windows 编译失败，已用纯 Python 重写 |

---

## 3. 统一接口使用指南

### 3.1 基本调用

```python
from network_dismantling.unified_interface import dismantle, METHOD_REGISTRY
import networkx as nx

# 生成测试网络
G = nx.barabasi_albert_graph(100, 4, seed=42)

# 查看所有可用方法
print(METHOD_REGISTRY.keys())

# 调用拆解算法
seq = dismantle(G, method='CI_L2', stop_condition=10)
# seq: 节点移除顺序列表（原始节点 ID）
```

### 3.2 接口参数

```python
dismantle(G, method, stop_condition=None, **kwargs)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `G` | `networkx.Graph` | 输入图（有向图会自动转为无向图） |
| `method` | `str` | 方法名，必须在 `METHOD_REGISTRY` 中 |
| `stop_condition` | `int` | 当最大连通分量（LCC）≤ 此值时停止；若为 None 则拆完所有节点 |
| `**kwargs` | - | 方法特定参数（如 `seed`, `model_path` 等） |

### 3.3 图标准化

统一接口内部会自动执行：
1. 将图转为无向简单图（去除自环、重边）；**例外**：`DIRECTED_METHODS = {"TAD"}` 中的方法
   保留原始方向（标准化为 `DiGraph`），其余方法仍走无向投影
2. 将节点重新编号为 `0, 1, ..., n-1`
3. 若方法返回的序列不完整，剩余节点按度降序补全
4. 将结果映射回原始节点 ID

---

## 4. 各算法详细说明

### 4.1 静态启发式（Heuristics）

基于节点中心性一次性计算分数，按分数降序移除。速度快，适合大规模网络。

#### `degree` — 度中心性
- **原理**：移除度数最高的节点
- **复杂度**：`O(n log n)`（排序）
- **参数**：无
- **适用场景**：大规模网络快速基准

#### `pagerank` — PageRank
- **原理**：基于 Google PageRank 算法的重要性排序
- **复杂度**：`O(n log n)`
- **参数**：无

#### `betweenness` — 介数中心性
- **原理**：经过该节点的最短路径数量
- **复杂度**：`O(n · m)`，大图极慢
- **参数**：无
- **注意**：BA-1000 上约需 100+ 秒，建议仅用于小规模网络

#### `eigenvector` — 特征向量中心性
- **原理**：邻接矩阵主特征向量对应的节点权重
- **复杂度**：`O(n log n)`
- **参数**：无

#### `random` — 随机移除
- **原理**：随机打乱节点顺序后移除
- **复杂度**：`O(n)`
- **参数**：`seed`（可选）

```python
seq = dismantle(G, 'degree', stop_condition=10)
seq = dismantle(G, 'random', stop_condition=10, seed=42)
```

---

### 4.2 精确解：`brute_force`

- **原理**：枚举所有大小为 k 的节点组合，找使 LCC 最小的组合
- **复杂度**：`O(C(n,k))`，仅适用于 n ≤ 30 的小网络
- **参数**：
  - `max_k=10`：最大搜索的节点组合大小
- **适用场景**：小网络的精确基准

```python
seq = dismantle(G, 'brute_force', stop_condition=5, max_k=8)
```

---

### 4.3 Collective Influence：`CI_L1`, `CI_L2`, `CI_L3`

- **原理**：`CI_ℓ(i) = (k_i - 1) Σ_{j∈∂B(i,ℓ)} (k_j - 1)`，考虑 ℓ-hop 邻居影响的节点重要性
- **实现**：调用编译好的 `CI.exe`（`CI_HEAP.c`，MinGW/gcc 编译）。wrapper 在
  `network_dismantling/CI/` 下建临时目录（避免系统临时目录不可写时 `CI.exe` 静默写出空文件），
  并校验输出非空——旧版遇到空输出会静默退化成"按度补齐"。
- **复杂度**：取决于 `ℓ` 和网络结构，通常 `O(n · d^ℓ)`
- **参数**：
  - `l`：已在方法名中固定（L1=1, L2=2, L3=3）
- **注意**：`CI.exe` 必须存在且可执行

```python
seq = dismantle(G, 'CI_L2', stop_condition=10)  # 最常用
```

---

### 4.4 CoreHD

- **原理**：三步策略：
  1. **Fix0**：从 2-core 中迭代移除最大度节点
  2. **大树拆分**：对超过阈值的大树组件，找使最大子树最小的分割点
  3. **贪心回插**：尝试将被移除节点加回，若不导致组件超标则保留
- **实现**：纯 Python/networkx，基于 C++ 源码重构
- **复杂度**：`O(n log n)` 到 `O(n^2)`，取决于网络结构
- **参数**：
  - `seed`：随机种子（用于 Fix0 阶段的节点平局打破）

```python
seq = dismantle(G, 'CoreHD', stop_condition=10, seed=42)
```

---

### 4.5 GND / EGND

#### `GND` — Generalized Network Dismantling
- **出处**：Ren, Gleinig, Helbing, Antulov-Fantulin, *Generalized network dismantling*,
  PNAS 116(14), 6554–6559 (2019)；官方 C++ `network_dismantling/GND/GND.cpp`。
- **原理**（与 `GND.cpp` 对齐）：
  1. 提取最大连通分量（GCC）；
  2. 幂迭代求 Fiedler 向量：每次迭代对平移拉普拉斯 `L̃ = d_max·I − L` 做 **两次** 乘法，
     再减均值并归一化（即 `x ← normalize(L̃²x)`），迭代 `30·log n·√log n` 次；
  3. 按向量符号把 GCC 二分，并对"邻居全在对面"的节点做最多 5 轮翻转修正；
  4. 构建跨分区的割边图；
  5. 贪心顶点覆盖：每次取 `weight / 当前割边度` 最小者（策略 3 传全 1 权重，
     等价于"覆盖最多剩余割边优先"；策略 1 传 GCC 度），同分取最小下标；
  6. 移除覆盖集，重复直到 GCC ≤ `stop_condition`。
- **实现**：纯 Python（`scipy.sparse` 稀疏矩阵 + 邻接集合 + 惰性堆）。
- **复杂度**：每轮 `O(iter·m)`（幂迭代）+ `O(|E_cut| log |V_cover|)`（覆盖）。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `remove_strategy` | 3 = 无权（默认），1 = 加权 |
  | `maxiter` | 幂迭代次数，默认 `30·log(n)·√log(n)` |
  | `seed` | 幂迭代初值种子 |

- **性能修复（2026-11）**：旧实现把顶点覆盖写成"每挑一个节点就重建剩余割边集合并为每个
  节点重算覆盖度"，复杂度 `O(|E_cut|·|V_cover|)` 每步，在稠密真实拓扑上单轮就要几分钟
  （表现为"卡死"）。现改为邻接集合 + 惰性堆，`O(|E_cut| log |V_cover|)`；
  同时修正了堆的 stale-entry 判定（旧判定会接受过期的更小键值，导致贪心顺序错乱、
  覆盖集偏大）与幂迭代的每轮乘法次数。BA-1000 从"卡死"降到 **0.26 s**。

#### `EGND` — Ensemble GND
- **原理**：运行 GND 多次（默认 10 次），每次用不同随机种子，取移除节点数最少的结果。
  GND 对幂迭代初值敏感（BA-200 上单次 5 个种子的 rem_num 极差约 4），集成能稳定结果。
- **参数**：`runs=10`（运行次数）、`remove_strategy`（同 GND）。

```python
seq = dismantle(G, 'GND', stop_condition=10, seed=42)
seq = dismantle(G, 'EGND', stop_condition=10, runs=10, seed=42)
```

**注意**：本库的 GND 是官方的纯 Python 移植（官方需要 Boost）。装好 MinGW + Boost 后可用
`python scripts/verify_gnd_against_cpp.py --boost E:\tools\boost_1_85_0` 现场编译 `GND.cpp`
并逐图对比：BA/WS/ER 主基准上本库需要的移除数是官方的 **1.01–1.09 倍**（9 张图平均 1.17，
其中 Abilene 上官方自己没到阈值、Aconet 差距 1.40）。构件步骤见
`docs/LATEST_METHODS_2026.md` §7。所以 BA-500 上本库 138–141 与官方 129 基本一致，
而 CoreHD 的 108 说明 CoreHD 在该实例上确实更好。

---

### 4.6 EI：`EI_s1`, `EI_s2`

- **出处**：Clusella, Grassberger, Pérez-Reche, Politi, *Immunization and Targeted
  Destruction of Networks using Explosive Percolation*, Phys. Rev. Lett. 117, 208301 (2016)。
- **原理**（对齐官方 `Library/exploimmun.c`）：
  1. **有效度**：节点统计其当前有效度 ≤ `eff_thr=6` 且度 > 1 的邻居数；按作者写法
     **原地**（Gauss-Seidel）反复扫描到收敛；
  2. **长大保留集 S**：从空集开始，每步从 V\S 抽 `min(kk, |V\S|)` 个候选，用 σ 核函数打分
     （越低越优），把最优节点并入 S。σ=1：`eff(u) + Σ(√s−1)`；σ=2：`k + c2/n`
     （k = 候选邻居落在 S 中的不同分量数，c2 = 其中第二大分量规模）；
  3. 若并入后 LCC(S) > `stop_condition` 就停止 —— LCC(S) 对 S 单调，后续并入不可能再回到阈值内；
  4. **拆解集 = V \ S**：删掉它，残图恰为 S，其 LCC ≤ 阈值。
- **顺序**：EI 本质是集合型方法（官方程序只输出集合）。本实现对 V\S 用 EI 核函数排序——
  最能把 S 的分量连起来的连接型节点先删，使中间轨迹更平滑，集合本身不变。
- **实现**：纯 Python/networkx（无 graph_tool）。保留集只增不减，故用并查集维护其分量，
  等价于官方的 Newman–Ziff 记账但更省。
- **复杂度**：`O(|S|·kk·d̄ + n·α(n))`；n=500 约 0.4–0.6 s，n=200 约 0.05–0.1 s。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `sigma` | 已在方法名中固定（s1→σ=1, s2→σ=2） |
  | `kk=1000` | 每步候选节点数 |
  | `eff_thr=6` | 有效度的度阈值（作者固定为 6） |
  | `seed` | 候选抽样种子 |

- **修复记录（2026-11）**：旧实现的收敛循环用 Jacobi 更新（每轮写入新数组再与上一轮比较），
  在 BA(30,2) 上出现周期 2 振荡（第 1 轮的状态在第 3 轮重现），`while` 永不退出 ——
  这就是 EI 在任何图上都挂死的原因（n=30 也跑不完）。同时旧实现把结果重排成
  "补集按度降序"，丢掉了方法自身的决策。现按官方"原地更新 + 前向构建保留集"重写；
  **修复前得到的 EI 数值不能再用**。
- **与官方 C 程序的比对**（`scripts/verify_ei_against_c.py`，现场用 gcc 编译
  `EI/Library` 并注入确定性初值）：

  | 图 | C 保留集 | Python 保留集 | 集合一致 | 序列一致 | C 自报 LCC / 阈值 |
  |---|---:|---:|---|---|---|
  | BA60 / BA100 / WS50 / Abilene | 38 / 75 / 28 / 1 | 同 | ✅ | ✅ | 阈值内 |
  | ER80 / Aconet / Geant2012 | 51 / 11 / 29 | 47 / 17 / 29 | ❌ | ❌ | **50/7、10/2、22/4（超出阈值）** |
  | Aarnet | 1 | 5 | ❌ | ❌ | 1/1（两者都合法，本库保留更多） |

  结论：官方程序有两处未初始化读取（候选 `id`、`effective_degree`），且
  `newman_ziff_back` 用可能已失效的根节点记录最大分量，导致 ER80/Aconet/Geant2012 上
  它打印的"保留集"自身 LCC 远超阈值（50 vs 7 等）。在它行为良定义的图（BA/WS/Abilene）
  上，本库与它**逐节点一致**；在其它图上本库的保留集始终满足 LCC ≤ 阈值（9/9 验证）。
  因此对齐目标是"论文定义的方法"，不是那两处 UB 的具体结果。
- **注意**：论文中 σ=2 是在 σ=1 到达阈值后的**第二阶段**；本库把 `EI_s2` 作为独立方法从头运行，
  因此单独跑通常弱于 `EI_s1`（见 `docs/LATEST_METHODS_2026.md` §5 对照表）。

```python
seq = dismantle(G, 'EI_s1', stop_condition=10, seed=42)
seq = dismantle(G, 'EI_s2', stop_condition=10, seed=42)
```

---

### 4.7 多尺度纠缠：`entanglement_small`, `entanglement_mid`, `entanglement_large`

- **原理**：基于信息论（Shannon 熵）的节点重要性度量。节点纠缠度越高，移除后对网络连通性的破坏越大。
- **实现**：networkx 版本，去除了原 graph_tool 依赖
- **复杂度**：取决于网络规模，通常 `O(n^2)` 到 `O(n^3)`
- **参数**：无

```python
seq = dismantle(G, 'entanglement_small', stop_condition=10)
```

---

### 4.8 顶点纠缠：`vertex_entanglement`

- **原理**：纯 numpy 谱计算，通过图的谱特性度量节点对网络连通性的贡献
- **实现**：`VertexEnt_nx`，纯 numpy + networkx，无需 graph_tool
- **复杂度**：谱计算主导，约 `O(n^3)` 或 `O(m·k)`（k 为迭代次数）
- **参数**：无

```python
seq = dismantle(G, 'vertex_entanglement', stop_condition=10)
```

---

### 4.9 GDM / GDM+R

#### `GDM` — Graph Dismantling Machine
- **原理**：
  1. 用 GAT（Graph Attention Network）一次性预测所有节点的拆解重要性分数
  2. 按分数降序逐步移除节点，检查 LCC 是否达标
- **模型**：3 层 GATConv，参数量约 12KB，训练于 4138 个真实网络（带 CoreHD 伪标签）
- **实现**：PyTorch + PyTorch Geometric
- **复杂度**：推理 `O(m·h)`（h=注意力头数），单次前向传播即可得全图分数
- **参数**：
  - `model_path`：模型权重路径（默认 `network_dismantling/GDM/models_newpg/gdm_nx_best.pth`）
  - `device`：推理设备（自动检测 CUDA，否则 CPU）

#### `GDM+R` — GDM + Reinsertion
- **原理**：在 GDM 初始序列基础上，尝试按逆序回插已移除节点。若回插后 LCC 仍 ≤ stop_condition，则保留该节点在图中。
- **效果**：通常使 rem_num 减少 10-30%
- **参数**：同 GDM

```python
seq = dismantle(G, 'GDM', stop_condition=10)
seq = dismantle(G, 'GDM+R', stop_condition=10)
# 或指定自定义模型
seq = dismantle(G, 'GDM+R', stop_condition=10, 
                model_path='path/to/custom_model.pth',
                device='cuda')
```

**注意**：GDM 模型权重仅 34 KB，推理速度快（BA-1000 约 4.5 秒）。

**权重与源码**：模型定义（`GDM/models/`，含 `GAT.py` 与 `layers/`）已入库；权重
`gdm_nx_best.pth` 不入库（`*.pth` 被忽略），从作者的 Hugging Face 数据集取：

```bash
# https://huggingface.co/datasets/huzhzh/Network_datasets
curl -L -o network_dismantling/GDM/models_newpg/gdm_nx_best.pth \
  https://hf-mirror.com/datasets/huzhzh/Network_datasets/resolve/main/gdm/gdm_nx_best.pth
```

（国内直连 huggingface.co 会被重置，用 `hf-mirror.com` 镜像。）

---

### 4.10 FINDER

- **原理**：强化学习（DQN）+ GraphSAGE
  1. 每步用 GraphSAGE 计算节点 embedding
  2. action embedding × global embedding → Q-value
  3. 选 Q-value 最大的节点移除
  4. 重复直到所有边被覆盖
- **模型**：预训练于 n=30~50 的合成 BA 网络（`nrange_30_50_iter_78000.ckpt`）
- **实现**：TensorFlow 1.15 + 纯 Python 数据准备（已替代原 Cython 扩展）
- **复杂度**：每步需一次 TF 前向传播，BA-1000 约 1.6 秒
- **环境**：必须在 `finder_tf` conda 环境中运行
- **调用方式**：不通过统一接口，直接使用 `finder_pure.py`

```python
# 必须在 finder_tf 环境中运行
import sys
sys.path.insert(0, 'network_dismantling/FINDER_ND')
from finder_pure import FINDER_Pure
import networkx as nx

dqn = FINDER_Pure()
dqn.LoadModel('network_dismantling/FINDER_ND/models/nrange_30_50_iter_78000.ckpt')

G = nx.barabasi_albert_graph(100, 4, seed=42)
solution, time_cost = dqn.EvaluateRealData(G, stepRatio=0.01)
```

**跨环境限制**：FINDER 无法直接注册到 `kanResilience` 环境的统一接口中（Python 3.7 vs 3.10 不兼容）。若需在统一对比中使用，建议：
1. 在 `finder_tf` 中独立运行 FINDER
2. 将结果保存为 CSV/JSON
3. 在 `kanResilience` 中读取合并

---

### 4.11 MIND — Message Iteration Network Dismantler（AAAI-26 oral）

- **出处**：Tian, Ferraro, Shorten, Jalili, Hamedmoghadam, *Learning Network Dismantling
  Without Handcrafted Inputs*, AAAI 2026（oral），arXiv:2508.00706；代码
  https://github.com/HaozheTian/MIND-ND
- **原理**：
  1. 每个节点以常量特征初始化，连续 6 层消息传递得到 **message-iteration profile**
     （消除了对手工结构特征的依赖）；
  2. **all-to-one attention** 把整图状态与候选节点表示聚合，读出每个候选的 Q 值；
  3. SAC 策略在小型合成图上训练，逐步移除 Q 值最大的节点，直到 LCC < 10%·n。
- **实现**：`network_dismantling/MIND/`。官方源码（commit `80d5b3c`）以子包形式 vendored，
  权重 `upstream/saved/mind.ckpt`（2.6 MB）随库分发，运行时无需下载。相对上游只有两处
  **非数值**改动：包内 import 改为相对导入（避免遮蔽顶层的 `env`/`networks`/`utils`），
  以及索引张量显式 `torch.int64`（Windows 上 NumPy 会保留 int32，PyG scatter 需要 int64）。
- **复杂度**：每步一次前向，约 `O(n + m)`；千节点图约 1–3 秒（GPU 更快）。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `model_path` | 权重路径，默认 `network_dismantling/MIND/upstream/saved/mind.ckpt` |
  | `device` | `cuda` / `cpu`，默认自动检测 |
  | `verbose` | 打印官方 `validate` 的每图 AUC |

- **注意**：官方策略自带停止规则（LCC < 10%·n），因此当 `stop_condition` 更严格时，
  序列会比所需的短，其余节点按度降序补齐（库的统一约定）；依赖 `igraph`、`torch_scatter`。

```python
seq = dismantle(G, 'MIND', stop_condition=10)
seq = dismantle(G, 'MIND', stop_condition=10, device='cpu')
```

---

### 4.12 TAD — 有向网络的营养级拆解（Nature Communications 2026）

- **出处**：Liu, Hu, Wang, Liu, Zhang, *Optimal dismantling of directed networks*,
  Nature Communications 17, 7866 (2026), doi:10.1038/s41467-026-74467-1（arXiv:2512.11416）；
  代码 https://github.com/GavinHust/TAD
- **原理**：
  1. 求营养级 `h`：`(diag(k_in + k_out) − A − Aᵀ) h = k_in − k_out` 的最小二乘解，平移使 `min(h)=0`；
  2. **network incoherence (NI) 中心性** `F_i = Σ_j Â_ij (|h_j − h_i| + 1)²`，其中 `Â` 只保留
     反向边（`h_j < h_i`）并把贡献同时记到两端 —— 高分节点落在维持 GSCC 的有向环上；
  3. 按 `F_i` 降序移除（分数只算一次，静态排序，与作者 `TAD_analysis.py` 一致）。
- **实现**：`network_dismantling/TAD/tad_nx.py`，纯 `numpy`/`scipy.sparse`，用稀疏 Laplacian
  求解，避免官方实现里的 `n×n` 稠密矩阵。
- **与官方实现的一致性**：在作者发布的 1000 节点 ER/SF 图上，营养级最大偏差 `2e-8`，
  全局 incoherence `F` 完全一致，GSCC 曲线与作者发布的 `*_back.npy` **逐点相同**（最大偏差 0.0），
  10 张图上 NI 排序与 `back` 排序完全相同。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `target` | `"lcc"`（默认，本库口径）或 `"gscc"`（论文口径，需有向图） |
  | `orientation` | 仅对无向输入有效：`"random"`（默认，固定种子随机定向）/ `"bidirected"` |
  | `seed` | 随机定向的种子 |

- **有向 vs 无向**：NI 中心性只在有向网络上非平凡。对称图里每条边都是互惠的
  （`k_in == k_out`），线性系统右端为零 → `h` 为常数 → 所有 `F_i = 0`，排序退化成节点编号顺序。
  这是度量的数学性质，不是实现缺陷。因此无向输入默认走固定种子随机定向并发出一次
  `RuntimeWarning`；`orientation="bidirected"` 保留用来复现该退化现象。库的
  `DIRECTED_METHODS` 集合保证 `dismantle()` 对 TAD 不会把有向图压成无向图。
- **效果**：在按作者生成器构造的有向 SF 网络（n=1000，λ=2.2–3.2）上，GSCC-AUC 0.0135，
  优于 PageRank 0.0335、自适应度 0.0476、随机 0.0800；有向 ER 上 AUC 仍最好，但到达阈值
  所需移除数略多于自适应度（379.5 vs 355.0），与论文"ER 高 incoherence 时优势减弱"的结论一致。
  在**无向**拓扑网络上（随机定向约定）TAD 不如 degree —— 这说明它的价值来自真实的方向性。

```python
seq = dismantle(DiGraph, 'TAD', stop_condition=10, target='gscc')  # 论文口径
seq = dismantle(G, 'TAD', stop_condition=10)                        # 无向图：随机定向
```

---

### 4.13 AutoSND — LLM 三阶段自动启发式搜索（2026）

- **出处**：Hu, Fan, Deng, Cao, *AutoSND: From Execution Evidence to Structural Policies
  for Automated Network Dismantling Heuristic Discovery*, arXiv:2608.03653 (2026)；
  代码 https://github.com/MirrorNew/AutoSND
- **原理**：三阶段树搜索，产出的是**完整可执行程序**而非打分函数：
  - Stage I 从简单启发式出发广泛生成候选，归档执行证据（质量、耗时、失败状态）；
  - Stage II 把证据编译成结构策略（允许的局部信号、邻域访问、状态更新范围）；
  - Stage III 以策略为条件继续搜索，得到质量优先（`AutoSND-Q`）与速度优先（`AutoSND-S`）候选。
- **实现**：`network_dismantling/AutoSND/`（上游源码 + `integration_adapters.autosnd_search_order`）。
  候选程序在 `multiprocessing` 子进程里执行并带超时保护。
- **参数 / 环境**：

  | 项 | 说明 |
  |---|---|
  | `AUTOSND_API_URL` / `AUTOSND_API_KEY` / `AUTOSND_MODEL` | OpenAI 兼容接口；缺一即报错 |
  | `.autosnd.env` | 可选：仓库根目录的 `KEY=VALUE` 文件（**git-ignored**），免去每次导出环境变量；环境变量优先 |
  | `AUTOSND_RETRIES` | 单次 HTTP 失败的重试次数，默认 4（上游默认 2 偏紧，DeepSeek 偶发 429/重置） |
  | `selection` | `"quality"`（默认）或 `"speed"` |
  | `config_path` | 默认 `upstream/configs/smoke.yaml`（4/4 候选）；DeepSeek 建议用 `configs/smoke_deepseek.yaml`（8/8） |
  | `llm_client` | 可直接注入 `LLMClient`（离线契约测试用） |

- **实测（DeepSeek 后端，`configs/smoke_deepseek.yaml`）**：karate(34) 到 LCC ≤ 1 需 **14** 次移除
  （degree 20，CoreHD/GND 14）；BA(60,3) 到 LCC ≤ 6 需 **20** 次移除，31–35 s、约 20 次 LLM 调用。
  用上游 4/4 的 smoke 预算时 DeepSeek 经常整批候选无效而中止，8/8 才稳定。
- **为弱代码模型做的容错（本地 patch，搜索语义不变）**：
  1. Stage II 的 `cap_bounds` 键名在 prompt 里没有枚举，DeepSeek 会自造（如 `neighbor_scope_max`）；
     现在 prompt 显式列出允许键，解析时**丢弃未知键**而不是作废整条 proposal；
  2. LLM-Struct 越界取值（未知 family/signal）改为**裁剪/回退**（family→`other`，未知信号丢弃），不再整体报错；
  3. 生成失败（无代码）的候选不再调用 LLM-Struct，直接采用 prompt 规定的中性结构；
  4. `LLMClient` 重试次数可配（默认 4），避免单次瞬时 HTTP 错误中断整场搜索。
- **注意**：
  - **每次调用都重新搜索**（不是加载固定策略），成本随候选数线性增长；产物写入 `runs/AutoSND/<时间戳>/`；
  - 结果**随机**：LLM 生成的候选可能整批无效，此时会抛错（体检脚本会自动重试一次）；
  - Windows 下必须在 `if __name__ == "__main__":` 保护的脚本里调用（子进程 spawn 会重新导入主模块）；
  - 该方法是目前唯一"LLM 原生"的拆解方法（LLM 生成拆解程序），与 GraphCLIP 的"大模型表征"路线不同。

```python
# Windows: 放在 main guard 内
seq = dismantle(G, 'AutoSND', stop_condition=10)
seq = dismantle(G, 'AutoSND', stop_condition=10, selection='speed')
```

---

### 4.14 GraphCLIP — 图基础模型读数（WWW 2025）

- **出处**：Zhu et al., *GraphCLIP: Enhancing Transferability in Graph Foundation Models
  for Text-Attributed Graphs*, WWW 2025；代码 https://github.com/ZhuYun97/GraphCLIP
- **原理**：12 层 GPS 图编码器（1024 通道）与**冻结**的 all-MiniLM-L6-v2 文本塔做对称
  InfoNCE 对齐，输入是（根子图，图摘要）对；把子图/中心节点表示迁移到下游任务，无需目标图微调。
- **为什么不能直接用官方权重**：GraphCLIP **没有 intervention head**，且发布权重只在 Google
  Drive、训练于带文本属性的引文网络。因此本库按参考项目（P06-ARCH-HDKR）的 GFM 基线做法：
  1. 用确定性结构句子（度、聚类、coreness、邻居平均度）替代不存在的文本属性；
  2. 用 GraphCLIP 自己的目标函数（官方架构与损失、冻结文本塔）在固定种子生成的小型合成图池上预训练；
  3. 用 ridge 读数把 768 维节点表示回归到**半径 2 的 collective influence** 分数，按该分数降序拆解。
  于是它是一个"**用本库图重训 GraphCLIP 目标函数**"的基线，不是作者发布的 checkpoint；
  这一点写进了产物元数据。
- **成本**：训练 12 张图（n=100–200）×3 epoch ≈ 数分钟（GPU）；推理约 70 ms/节点
  （每节点一个根子图前向），因此默认只在小图上跑。读数在训练池上的 R² ≈ 0.70。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `model_path` | 产物路径，默认 `network_dismantling/GraphCLIP/checkpoints/graphclip_nd.pt`（git-ignored） |
  | `device` | 默认自动检测 |

```bash
python scripts/train_graphclip.py                  # 只需跑一次
```

```python
seq = dismantle(G, 'GraphCLIP', stop_condition=10)
```

---

### 4.15 NIRM — 从微型网络训练的影响力排序（CIKM 2022）

- **出处**：Jiazheng Zhang, Bang Wang, *Dismantling Complex Networks by a Neural Model
  Trained from Tiny Networks*, CIKM'22 (2022)。
- **原理**：把拆解看作节点影响力排序：用极小的合成网络训练一个 GAT 编码器，
  一次前向给全图节点打分，按分数降序拆解（one-pass）。属于监督式 GNN 路线，
  与 GDM 同族但训练图更小、不做逐点决策。
- **实现**：`integration_adapters.nirm_order` 复现官方 `Test.py` 的五个手工特征
  （度、二阶邻居数、邻居平均度、聚类系数、常数列，逐列归一化）、邻接非零序构建
  `edge_index`、`NIRM()` 前向与 `topk` 排序。PyG 1.7 → 2.7 的权键迁移
  （`att_l/att_r` → `att_src/att_dst`，`lin_l/lin_r` → `lin`）在加载时校验，
  缺键或多键直接报错，不会静默忽略。权重
  `upstream/checkpoints/NIRM_onepass.pkl`（24 KB）随库分发。
- **参数**：

  | 参数 | 说明 |
  |---|---|
  | `model_path` | 权重路径，默认 `upstream/checkpoints/NIRM_onepass.pkl` |
  | `device` | 默认 `cpu`；大图可传 `cuda` |

- **复杂度**：一次 GAT 前向 `O(m·h)`；模型按「权重 + device」缓存，首次加载约 6 s，
  之后重复调用约 0.01 s。
- **注意**：返回作者的**完整排序**（不做截断），`dismantle()` 原样返回；
  依赖 `torch` + `torch_geometric`。

```python
seq = dismantle(G, 'NIRM', stop_condition=10)
```

---

## 5. 结果文件说明

### 5.1 重复实验结果

| 文件 | 内容 | 行数 |
|------|------|------|
| `results/results_repeated_main.csv` | 6 方法 × 3 网络 × 7 规模 × 20 次 | 2521（含表头） |
| `results/results_repeated_finder.csv` | FINDER × 3 网络 × 7 规模 × 20 次 | 421（含表头） |
| `results/dismantling_results.xlsx` | 合并后的均值/标准差/透视表 | 6 个 Sheet |

### 5.2 Excel 文件结构

| Sheet | 说明 |
|-------|------|
| `Summary_Mean_Std` | 均值 ± 标准差（完整表格，4 位小数） |
| `Mean_Only` | 仅均值（论文用简洁版） |
| `Stddev_Only` | 仅标准差 |
| `Raw_Data` | 2940 行原始实验数据 |
| `AUC_Pivot` | 方法 × 网络的 AUC 均值透视表 |
| `RemNum_Pivot` | 方法 × 网络的 rem_num 均值透视表 |

---

## 6. 已知限制与注意事项

### 6.1 环境隔离

| 方法 | 所需环境 | 原因 |
|------|---------|------|
| degree, CI_L2, CoreHD, GND, EI, entanglement, vertex_entanglement, GDM, GDM+R | `kanResilience` | Python 3.10 + PyTorch 2.3 |
| MIND | `kanResilience` + `igraph` + `torch_scatter` | 官方 `DismantleEnv` 用 igraph 作容器 |
| NIRM | `kanResilience` + `torch_geometric` | 一次 GAT 前向；权重 24 KB 随库 |
| TAD | 任意（`numpy`/`scipy` 即可） | 纯稀疏线性代数 |
| GraphCLIP | `kanResilience` + `torch_geometric`（训练另需 `transformers`） | GPS 编码器；推理不加载文本塔 |
| AutoSND | `kanResilience` + LLM API | 候选程序在子进程中执行 |
| FINDER | `finder_tf` | Python 3.7 + TensorFlow 1.15 |

**无法跨环境 import**。FINDER 的 `.ckpt` 权重格式为 TF 1.x 专有，无法加载到 PyTorch 中。

### 6.2 方法适用性

| 方法 | 小图 (n<100) | 中图 (100-500) | 大图 (500+) | 备注 |
|------|-------------|---------------|------------|------|
| brute_force | ✅ 精确 | ❌ 不可行 | ❌ 不可行 | 仅 n ≤ 30 |
| betweenness | ✅ | ⚠️ 慢 | ❌ 极慢 | BA-1000 需 100+s |
| GND | ✅ | ⚠️ 慢 | ❌ 极慢 | BA-1000 需 15+s |
| CI_L2 | ✅ | ✅ | ✅ | 综合最优 |
| CoreHD | ✅ | ✅ | ✅ | ER 上优于 BA |
| GND / EGND | ✅ | ✅ | ✅ | 顶点覆盖改为堆式贪心后 n=1000 约 0.3 s；EGND = 10 次取最优 |
| EI_s1/EI_s2 | ✅ | ✅ | ✅ | 集合型；n=500 约 0.1 s |
| GDM/GDM+R | ✅ | ✅ | ✅ | 需 PyTorch |
| FINDER | ✅ | ✅ | ✅ | 需 TF 1.x |
| MIND | ✅ | ✅ | ✅ | 官方策略自停于 10%·n，余下按度补齐 |
| NIRM | ✅ | ✅ | ✅ | 一次 GAT 前向，权重仅 24 KB |
| TAD | ✅ | ✅ | ✅ | 有向图才有意义；无向图退化为度排序 |
| GraphCLIP | ⚠️ | ⚠️ | ❌ | 约 70 ms/节点（每节点一个根子图前向） |
| AutoSND | ✅ | ✅ | ✅ | 每次调用重新 LLM 搜索，成本最高 |
| degree | ✅ | ✅ | ✅ | 最快但效果一般 |

### 6.3 常见错误

| 错误 | 原因 | 解决 |
|------|------|------|
| `CI.exe not found` | 二进制未编译（被 `.gitignore` 的 `*.exe` 排除） | `python scripts/build_ci.py` |
| `ModuleNotFoundError: torch` | 未激活 `kanResilience` | `conda activate kanResilience` |
| `ModuleNotFoundError: igraph` / `torch_scatter` | MIND 依赖缺失 | `pip install igraph torch-scatter -f https://data.pyg.org/whl/...` |
| MIND 候选 `freeze_support` / 递归 `main` | AutoSND/MIND 的子进程 spawn | 把调用放进 `if __name__ == "__main__":` |
| `GraphCLIP artifact not found` | 未生成读数产物 | `python scripts/train_graphclip.py` |
| `LLM request failed` | 未设置 AutoSND 环境变量 | 配置 `AUTOSND_API_URL/KEY/MODEL` |
| `tf.sparse_placeholder` 警告 | TF 1.x API 已弃用 | 可忽略，不影响运行 |
| FINDER `Key Variable_X not found` | 多次创建 `FINDER_Pure` 实例 | 只创建一个实例并复用 |
| GDM 模型路径错误 | `gdm_nx_best.pth` 不存在 | 见 §4.9：从 HF 数据集 `huzhzh/Network_datasets` 的 `gdm/` 下载到 `network_dismantling/GDM/models_newpg/` |

### 6.4 图输入要求

- 统一接口接受任意 `networkx.Graph`
- 有向图默认转为无向图；**TAD** 例外，保留方向（见 §4.12）
- 自环和重边会自动去除
- 节点 ID 可为任意可哈希类型（字符串、整数等），内部会自动重编号

---

## 7. 快速参考：一行代码调用所有方法

```python
import networkx as nx
from network_dismantling.unified_interface import dismantle, METHOD_REGISTRY

G = nx.barabasi_albert_graph(100, 4, seed=42)

# 所有 kanResilience 环境方法
methods = list(METHOD_REGISTRY.keys())  # 25 个方法
for method in methods:
    seq = dismantle(G, method, stop_condition=10)
    print(f"{method}: removed {len(seq)} nodes")

# FINDER（需在 finder_tf 环境中单独运行）
# 见 4.10 节示例代码
```

---

## 8. 引用与致谢

| 方法 | 原始论文 |
|------|---------|
| CI | Morone & Makse, *Nature* 2015 |
| CoreHD | Zdeborová et al., *Sci. Rep.* 2016 |
| GND/EGND | Wandelt et al., *Nature Commun.* 2018 |
| EI | Radicchi & Bianconi, *Phys. Rev. E* 2017 |
| GDM | Fan et al., *PNAS* 2020 |
| NIRM | Zhang & Wang, *CIKM* 2022 |
| FINDER | Fan et al., *NeurIPS* 2020 |
| Entanglement | 信息论网络鲁棒性系列工作 |
| **MIND** | Tian et al., *AAAI* 2026 (oral), arXiv:2508.00706 |
| **TAD** | Liu et al., *Nature Communications* 17, 7866 (2026), doi:10.1038/s41467-026-74467-1 |
| **AutoSND** | Hu et al., arXiv:2608.03653 (2026) |
| **GraphCLIP** | Zhu et al., *WWW* 2025 |

---

*文档生成时间：2026-11-26（2026 新增算法见 `docs/LATEST_METHODS_2026.md`）*  
*项目版本：v4-dismantling*
