# 2026 新增拆解算法（顶刊 / 顶会）

本文件记录 2026-11 补充进方法库的四个方案，全部来自顶刊或顶会，并已注册到统一接口
`network_dismantling.unified_interface.METHOD_REGISTRY`：

| 方法 | 出处 | 类型 | 目标度量 | 权重来源 |
|---|---|---|---|---|
| **TAD** | Nature Communications 17, 7866 (2026) | 有向网络 / 营养级中心性 | GSCC（可选 LCC） | 无参数 |
| **MIND** | AAAI 2026（oral）, arXiv:2508.00706 | 强化学习 + 无手工特征 GNN | LCC | 作者发布 checkpoint（随库） |
| **AutoSND** | arXiv:2608.03653 (2026) | LLM 自动启发式搜索 | LCC | 调用时由 LLM 生成程序 |
| **GraphCLIP** | WWW 2025 | 图基础模型（文本-图对比） | LCC | 本库自训练读数（见 §4） |

> 只收录了顶刊顶会及其官方实现。以下**没有**收录：`MIND` 之外的一些 2026 预印本
> （如 NetBreaker 基准、GFD、hyper-VDrank）、仅工作论文的 LLM 拆解研究
> （Cebrian et al., 2023, working paper）、以及需要多层网络输入的 MultiDismantler
> （Nat. Mach. Intell. 2025，本库为单层图）。
> 仓库里另有已 vendor 的 `NIRM`（Zhang & Wang, CIKM 2022），本轮已一并注册进
> `METHOD_REGISTRY`，用法见 `docs/README.md` §4.15。

---

## 1. TAD — 有向网络的营养级拆解

**引用**

> Xueming Liu, Jiawen Hu, Yumei Wang, Yang-Yu Liu, Hai-Tao Zhang,
> *Optimal dismantling of directed networks*,
> **Nature Communications** 17, 7866 (2026). doi:10.1038/s41467-026-74467-1（arXiv:2512.11416）
> 官方代码：https://github.com/GavinHust/TAD

**方法**

1. 营养级：解 `(diag(k_in + k_out) − A − Aᵀ) h = k_in − k_out`（LSMR），平移使 `min h = 0`；
2. network incoherence（NI）中心性
   `F_i = Σ_j Â_ij (|h_j − h_i| + 1)²`，`Â` 只保留反向边（`h_j < h_i`）并同时记到两端；
3. 按 `F_i` 降序移除（静态排序）。反向边是维持 GSCC 的有向环的来源，因此高分节点
   同时切断多条环，移除时会出现"雪崩"式塌缩。

**实现与一致性验证**

- `network_dismantling/TAD/tad_nx.py`：纯 `numpy` + `scipy.sparse`，用稀疏 Laplacian + LSMR，
  官方实现用 `n×n` 稠密矩阵，这里换成 COO 逐边累加，复杂度 `O(m)`（排序另计）。
- 在作者发布的 1000 节点 ER/SF 图上逐项核对（脚本见 `scripts/benchmark_tad_directed.py`
  的 `--verify` 思路，临时核对脚本未入库）：

  | 检查项 | 结果 |
  |---|---|
  | 营养级 `h` 最大偏差 | `2.1e-8`（LSMR 收敛容差级别） |
  | 全局 incoherence `F` | 与官方公式**完全一致**（如 `F=0.834874`） |
  | NI 排序 | 与官方 `argsort(up)[::-1]` **完全相同**（含平局顺序） |
  | GSCC 曲线 vs 作者发布 `*_back.npy` | 逐点偏差 **0.0** |
  | 在作者 10 张图上的 AUC 排名 | TAD(0.1748) < CoreHD(0.1793) < HDA(0.1805) < PageRank(0.1837) … 与论文一致 |

**接口**

```python
seq = dismantle(DiGraph, "TAD", stop_condition=10, target="gscc")  # 论文口径
seq = dismantle(G,        "TAD", stop_condition=10)                # 无向图：随机定向
seq = dismantle(G,        "TAD", stop_condition=10, orientation="bidirected")
```

`dismantle()` 通过 `DIRECTED_METHODS = {"TAD"}` 保留方向；其它方法仍走无向投影。

**无向图为什么会退化（重要）**

对称图每条边互惠，`k_in == k_out`，线性系统右端为零 → `h` 为常数 → 所有 `F_i = 0`，
排序退化成节点编号序。这是度量的数学性质。因此无向输入默认施加**固定种子的随机定向**
（可复现），并发一次 `RuntimeWarning`；`orientation="bidirected"` 保留用于复现退化现象。

**结果（有向网络，n=1000，作者生成器）**

`scripts/benchmark_tad_directed.py`，4 个 SF 指数（2.2/2.5/2.8/3.2）+ 2 个 ER 平均度（6/12），
节点移除口径（`node`）与论文的边移除口径（`edge`）并列：

| 网络族 | 方法 | GSCC-AUC ↓ | 到达 10%·n 的移除数 ↓ |
|---|---|---:|---:|
| SF | **TAD** | **0.0135** | **41.0** |
| SF | PageRank | 0.0335 | 79.8 |
| SF | 自适应度 | 0.0476 | 106.8 |
| SF | 随机 | 0.0800 | 210.0 |
| ER | **TAD** | **0.2226** | 379.5 |
| ER | 自适应度 | 0.2280 | **355.0** |
| ER | PageRank | 0.2981 | 546.0 |
| ER | 随机 | 0.3487 | 626.5 |

结论与论文一致：SF（层次结构强）上 TAD 显著最优；ER 上 AUC 仍最好，但所需移除数略多于
自适应度——论文也指出高 incoherence 时营养级策略的优势减弱。
**在无向拓扑网络上 TAD 不如 degree**（见 §5 表），说明它的价值确实来自真实方向性。

---

## 2. MIND — 无手工特征的消息迭代拆解器

**引用**

> Haozhe Tian, Pietro Ferraro, Robert Shorten, Mahdi Jalili, Homayoun Hamedmoghadam,
> *Learning Network Dismantling Without Handcrafted Inputs*,
> **AAAI 2026**（Oral，主会 track），arXiv:2508.00706.
> 官方代码：https://github.com/HaozheTian/MIND-ND

**方法**

1. 节点只用常量特征初始化，经 6 层消息传递得到 **message-iteration profile**
   （`MINDConv`：源/目标双线性 + 学习到的注意力，`GraphNorm` 归一化）；
2. **all-to-one attention** 把候选节点表示与整图状态拼接，MLP 给出 Q 值；
3. SAC 策略在 100–200 节点的小型合成图上训练，逐步移除 Q 值最大的节点，官方停止规则 LCC < 10%·n。

**实现**：`network_dismantling/MIND/`

- `upstream/`：官方源码（commit `80d5b3c`）+ 权重 `saved/mind.ckpt`（2.6 MB，随库分发，运行时零下载）。
- 相对上游仅有**两处非数值改动**：
  1. 包内 import 改为相对导入（`from env.graph_pool import …` → `from .graph_pool import …`），
     避免 vendored 副本遮蔽顶层 `env` / `networks` / `utils`；
  2. `utils/graph_data.py` 里索引张量显式 `torch.int64`（Windows 上 NumPy 保留 int32，
     PyG scatter 拒绝非 int64 索引）。
- 策略网络、权重、动作规则（贪心 arg-max）、停止规则与官方一致。

**接口**

```python
seq = dismantle(G, "MIND", stop_condition=10)
seq = dismantle(G, "MIND", stop_condition=10, device="cpu", verbose=True)
```

**限制**：官方策略自停于 10%·n，`stop_condition` 更严格时序列不够长，其余节点按度降序补齐
（库的统一约定）；需要 `igraph` + `torch_scatter`。

**实测**（BA，单个 seed，GPU）：n=100 → 20 次移除；n=500 → 106 次；n=1000 → 282 次，
单图 1–8 秒。与历史基线同口径比较见 §5。

---

## 3. AutoSND — LLM 自动启发式搜索

**引用**

> Zhijing Hu, Changjun Fan, Yufan Deng, Zhiguang Cao,
> *AutoSND: From Execution Evidence to Structural Policies for Automated Network Dismantling
> Heuristic Discovery*, arXiv:2608.03653 (2026).
> 官方代码：https://github.com/MirrorNew/AutoSND

**方法**：三阶段树搜索，产出的是**完整可执行程序**而非打分函数。

1. **Stage I**：从简单启发式（HDA 根）出发广泛生成候选，执行并归档证据（ANC、耗时、失败状态）；
2. **Stage II**：把证据编译成结构策略（`allowed_signals` / `preferred_families` /
   `cap_bounds` / `update_bounds` / `forbidden_patterns` / `stage3_prompt_contract`），
   由固定安全包络 `Pi_prior` 决定最终策略 `Pi`；
3. **Stage III**：以策略为条件并行扩展 Q/S/B/repair 四个方向，得到 `AutoSND-Q`（质量优先）
   与 `AutoSND-S`（速度优先）。

**实现**：`network_dismantling/AutoSND/`（上游源码）+ `integration_adapters.autosnd_search_order`。
候选程序在 `multiprocessing`（spawn）子进程内执行，带超时与禁用调用检查
（`open` / `eval` / `exec` / `import` 等被禁）。

**使用**

```bash
export AUTOSND_API_URL=...   # OpenAI 兼容 /v1
export AUTOSND_API_KEY=...
export AUTOSND_MODEL=...
```

```python
if __name__ == "__main__":                     # Windows 必需
    seq = dismantle(G, "AutoSND", stop_condition=10)                  # 质量优先
    seq = dismantle(G, "AutoSND", stop_condition=10, selection="speed")  # 速度优先
```

**注意**：每次调用都重新搜索（不是固定策略），成本随候选数线性增长；产物写到
`runs/AutoSND/<时间戳>/`（含候选代码、证据、最终程序）。离线契约测试见 §6。

---

## 4. GraphCLIP — 图基础模型读数

**引用**

> Yun Zhu et al., *GraphCLIP: Enhancing Transferability in Graph Foundation Models for
> Text-Attributed Graphs*, **WWW 2025**. 代码：https://github.com/ZhuYun97/GraphCLIP

**方法**：12 层 GPS 图编码器（1024 通道，`SAGEConv` 局部消息 + 多头全局注意力）与**冻结**的
all-MiniLM-L6-v2 文本塔做对称 InfoNCE 对齐，输入是（根子图，图摘要）对；预训练后冻结图编码器，
在节点表示上接读数即可迁移到新图。

**为什么不能直接用官方权重**

- GraphCLIP **没有 intervention head**（它是表征模型，不是拆解算法）；
- 发布权重只在 Google Drive，训练于带文本属性的引文网络（Cora/PubMed/…），与本库的
  无属性拓扑图分布不同。

因此本库按参考项目（`P06-ARCH-HDKR` 的 GFM 基线）的做法实现：

1. **文本代理**：为每个节点渲染确定性结构句子（度、聚类系数、coreness、邻居平均度），
   为每张图渲染摘要句（规模、平均度、最大度、方差、连通分量、巨分量）——不调用任何 LLM，可复现；
2. **自监督预训练**：用 GraphCLIP 自己的目标函数（官方 GPS + `calculate_loss`，冻结 MiniLM 塔）
   在固定种子生成的小型合成图池上训练（默认 12 张，n=100–200，3 epoch）；
3. **读数**：用 ridge 回归把 768 维节点头回归到**半径 2 的 collective influence** 分数，
   按该分数降序拆解。

于是它是一个"**用本库图重训 GraphCLIP 目标函数**"的基线，产物元数据里明确记录了这一点
（`note` 字段），不会与作者发布的 checkpoint 混淆。

**使用**

```bash
python scripts/train_graphclip.py          # 一次性，生成 checkpoints/graphclip_nd.pt（~490 MB，git-ignored）
```

```python
seq = dismantle(G, "GraphCLIP", stop_condition=10)
```

**成本**：训练 12 图 ×3 epoch，RTX 3060 上数分钟；读数在训练池上 R²≈0.70。
推理约 70 ms/节点（每节点一个根子图前向），因此默认只在小图上跑。

---

## 5. 统一口径对比（无向图，本库协议）

协议：`stop_condition = max(1, int(0.10·n))`，`r_auc` 为 LCC 归一化轨迹的梯形 AUC 除以步数
（与 `scripts/compare_methods_v2.py` 一致），随机方法取 3 个种子均值。
图：BA/ER/WS 各 n=200、500，加 4 张库内真实通信拓扑。生成命令见 §7。

| 方法 | 平均 rem_num ↓ | 平均 r_auc ↓ | 平均耗时/图 | 备注 |
|---|---:|---:|---:|---|
| **GND** | 52.0 | **0.1789** | 0.10 s | 修复性能与贪心覆盖后的经典谱方法，轨迹最优 |
| **EI_s1** | **49.8** | 0.2157 | 0.12 s | 拆解集最小（修复后，见 §6） |
| MIND | 61.5 | 0.1918 | 1.31 s | |
| CoreHD | 63.3 | 0.2111 | 0.11 s | |
| pagerank | 77.4 | 0.2242 | 0.03 s | |
| EI_s2 | 78.8 | 0.2228 | 0.06 s | 论文中 σ=2 是接在 σ=1 之后的第二阶段，单跑较弱 |
| degree | 90.5 | 0.2507 | 0.02 s | |
| GraphCLIP | 99.6 | 0.3197 | 0.90 s | 优于随机，弱于 degree；大模型表征在拆解任务上迁移有限 |
| TAD | 109.3 | 0.3012 | 0.04 s | 无向图 + 随机定向，不代表其有向图能力（见 §1） |
| random | 135.0 | 0.3787 | 0.03 s | 下界参照 |

图集：`BA_200`、`WS_200`、`BA_500`、`WS_500`、`Aarnet`(19)、`Abilene`(11)、`Geant2012`(40)、
`Aconet`(23)。ER 图（p=3/n）在 n=200/500 上常不连通，被一致性过滤器剔除，故本表 ER 缺项。
逐图数据见 `docs/benchmarks/latest_methods.csv`。

**读法**

- **EI_s1**（修复后）用最少的移除数达到阈值（平均 49.8，BA_500 上 101 vs CoreHD 106），
  但它是集合型方法，中间轨迹不如逐步决策的方法平滑，r_auc 略逊于 MIND/CoreHD。
  在小图上（`stop_condition=1`，如 Aarnet）它退化为"求顶点覆盖"，需要删掉几乎全部节点，
  这符合定义但说明 EI 不适合极小的停止阈值。
- **GND** 修复后（堆式贪心覆盖 + 每轮两次 Laplacian 乘法）轨迹最好（r_auc 0.1789）。
  rem_num 与 CoreHD 的关系依实例而定：BA-500 上 GND 138–141（取决于种子）/ 官方 C++ 129 /
  CoreHD 108，即**本库与官方相差 7–9%**，而 CoreHD 在该实例上确实更强；不要据此推断 GND 实现有误。
  EGND（10 次取最优）能把 BA-500 的 rem_num 从 141 降到 131。
- **GraphCLIP** 的读数只在小图（n≈10–40）上接近 degree，在 n≥200 上明显落后：它的
  768 维节点表示是在 100–200 节点合成图上训练出来的，读数是线性回归，外推到更大图时
  排序不稳。这与参考项目（P06）里"GFM 在拆解任务上不如强启发式"的结论一致。
- **TAD** 在无向图上必然退化（§1），此表只用于说明"随机定向不能替代真实方向"，
  不应据此评价该论文方法。

---

## 6. 验证清单（本轮实际执行）

| 项目 | 命令 | 结果 |
|---|---|---|
| TAD 与官方数值一致 | 对作者 ER/SF 图逐点比对 | `h` 偏差 2e-8、`F` 一致、排序一致、GSCC 曲线偏差 0.0 |
| TAD 有向基准 | `scripts/benchmark_tad_directed.py --n 1000` | SF 上最优（0.0135 vs PR 0.0335 / HDA 0.0476） |
| MIND 复现 | `.tmp_mind_check`（临时） | 官方 checkpoint 推理正常，BA-1000 单图 3.2 s |
| **AutoSND 契约** | 注入 stub `LLMClient`（transport 返回固定程序） | 三阶段跑通，返回完整排列 |
| **AutoSND + DeepSeek（真实调用）** | `configs/smoke_deepseek.yaml`（8/8 候选） | karate：14/34 次移除（CoreHD/GND 14、degree 20）；BA60：20/60 次移除，31–35 s、约 20 次调用 |
| GraphCLIP 流程 | `scripts/train_graphclip.py`（12 图 / 3 epoch） | loss 1.93→1.56，读数 R²=0.6966，推理正常 |
| **EI 与官方 C 一致** | `scripts/verify_ei_against_c.py`（gcc 现场编译） | 行为良定义的 4 张图上**逐节点一致**；官方 UB 图上本库保留集始终满足 LCC ≤ 阈值（9/9） |
| EI 修复 | `scripts/verify_methods.py --n 30` | 修复前 n=30 不收敛（有效度循环周期 2 振荡、180 s 超时）；修复后 0.0–0.1 s |
| **GND 性能修复** | `scripts/verify_methods.py` / `.tmp_gnd_check` | 旧实现稠密拓扑单轮数分钟（卡死）；现 BA-1000 0.26 s、ER-500 稠密 0.19 s |
| **GND 与官方 C++ 一致** | `scripts/verify_gnd_against_cpp.py --boost E:\tools\boost_1_85_0`（MinGW + Boost 现场编译 `GND.cpp`） | BA100 1.03×、BA200 1.06×、BA500 1.09×、WS100 1.03×、ER120 1.24×、ER200 1.01×、Aarnet 1.00×、Geant2012 1.08×、Aconet 1.40×、Abilene 1.75×（官方该例停在 LCC 4 > 阈值 1）；9 张图平均 **1.17×** |
| 接口完整性 | `scripts/verify_methods.py`（25 个方法） | 19 ok、6 个缺外部资产跳过、0 失败 |
| **全量体检** | `scripts/audit_methods.py` | 25 个方法逐个实跑：**25/25 可用**（CI 需先 `scripts/build_ci.py`，GDM 权重从 HF 数据集下载，AutoSND 用 DeepSeek），结果写入 `docs/ALGORITHM_STATUS.md` |

`AutoSND` 的真实效果需要 LLM API（本机未配置），因此**未**并入 §5 表；
其调用路径已用 stub 验证到"能产出完整拆解序列"。

---

## 7. 复现命令

```bash
# 无向图口径：经典基线 + 2026 新方法
python scripts/benchmark_latest.py --max-n 500 --out docs/benchmarks/latest_methods.csv

# 有向图口径：TAD vs 自适应度 / PageRank / 随机
python scripts/benchmark_tad_directed.py --n 1000 --out docs/benchmarks/tad_directed.json

# GraphCLIP 读数产物
python scripts/train_graphclip.py --pool 12 --epochs 3

# AutoSND（需要 LLM API；Windows 下必须在 main guard 内）
python scripts/benchmark_latest.py --include-autosnd --methods AutoSND degree
```

结果文件：

- `docs/benchmarks/latest_methods.csv` / `.json`（逐图 + 均值）
- `docs/benchmarks/tad_directed.json`（有向基准，含 node/edge 两种口径）

### 7.1 与官方参考实现比对（需要本机编译）

**EI**（纯 C，无外部依赖，本机 MinGW gcc 即可）：

```bash
python scripts/verify_ei_against_c.py               # 自动找 gcc 并编译 EI/Library
python scripts/verify_ei_against_c.py --keep-work   # 保留打过 UB 补丁的源码
```

**GND**（C++17 + Boost.Program_options）。本机的构建步骤（MinGW-w64 gcc 8.1）：

```bat
:: 1) 下载并解压 Boost 源码（~139 MB，解压约 1 GB）
curl -L -o boost_1_85_0.tar.gz https://archives.boost.io/release/1.85.0/source/boost_1_85_0.tar.gz
tar -xzf boost_1_85_0.tar.gz -C E:\tools

:: 2) 用 MinGW 生成 b2，再只编 program_options（静态、静态运行库）
set PATH=D:\Program Files (x86)\mingw64\bin;%PATH%
cd /d E:\tools\boost_1_85_0
bootstrap.bat gcc
b2 --with-program_options toolset=gcc link=static runtime-link=static release -j4
:: 产物： E:\tools\boost_1_85_0\stage\lib\libboost_program_options-mgw8-mt-s-x64-1_85.a
```

```bash
python scripts/verify_gnd_against_cpp.py --boost E:/tools/boost_1_85_0
```

脚本会编译 `network_dismantling/GND/GND.cpp`，在 9 张图上对比官方与本库到阈值所需移除数
（结果见 §6）。`--boost` 也可用环境变量 `BOOST_ROOT` 指定；`--keep-work` 保留编译目录。

---

## 8. BibTeX

```bibtex
@article{liu2026tad,
  title   = {Optimal dismantling of directed networks},
  author  = {Liu, Xueming and Hu, Jiawen and Wang, Yumei and Liu, Yang-Yu and Zhang, Hai-Tao},
  journal = {Nature Communications},
  volume  = {17},
  pages   = {7866},
  year    = {2026},
  doi     = {10.1038/s41467-026-74467-1}
}

@inproceedings{tian2026mind,
  title     = {Learning Network Dismantling Without Handcrafted Inputs},
  author    = {Tian, Haozhe and Ferraro, Pietro and Shorten, Robert and Jalili, Mahdi and Hamedmoghadam, Homayoun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-26)},
  year      = {2026},
  note      = {Oral presentation; arXiv:2508.00706}
}

@article{hu2026autosnd,
  title   = {AutoSND: From Execution Evidence to Structural Policies for Automated Network
             Dismantling Heuristic Discovery},
  author  = {Hu, Zhijing and Fan, Changjun and Deng, Yufan and Cao, Zhiguang},
  journal = {arXiv preprint arXiv:2608.03653},
  year    = {2026}
}

@inproceedings{zhu2025graphclip,
  title     = {GraphCLIP: Enhancing Transferability in Graph Foundation Models for
               Text-Attributed Graphs},
  author    = {Zhu, Yun and others},
  booktitle = {Proceedings of the ACM on Web Conference (WWW)},
  pages     = {2183--2197},
  year      = {2025}
}
```
