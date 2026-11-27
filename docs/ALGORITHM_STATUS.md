# 算法可用性清单

生成方式：`python scripts/audit_methods.py --n 60`（每个方法独立子进程实跑，BA 图，预算 600s）。

判定标准：接口返回**完整排列**（长度为 n、无重复、覆盖全部节点）且残图 LCC ≤ `stop_condition`（= 10%·n）才算 ✅。

## 汇总

- **可用**：22 个
- **可用但缺外部资产/凭据**：3 个
- **不可用（报错/超时/违约）**：0 个
- 合计注册方法：25 个

## 逐个状态

| 方法 | 状态 | 到阈值删除数 | 实跑耗时 | 说明 |
|---|---|---:|---:|---|
| `AutoSND` | ⚠️ 缺资产 | — | — | AUTOSND_API_URL 未设置 —— 配置 AUTOSND_API_URL / AUTOSND_API_KEY / AUTOSND_MODEL |
| `CI_L1` | ✅ 可用 | 20/60 | 0.01 s | n=60，20/60 次移除后 LCC 5 <= 6 |
| `CI_L2` | ✅ 可用 | 20/60 | 0.02 s | n=60，20/60 次移除后 LCC 6 <= 6 |
| `CI_L3` | ✅ 可用 | 37/60 | 0.02 s | n=60，37/60 次移除后 LCC 6 <= 6 |
| `CoreHD` | ✅ 可用 | 21/60 | 0.01 s | n=60，21/60 次移除后 LCC 5 <= 6 |
| `EGND` | ✅ 可用 | 25/60 | 0.68 s | n=60，25/60 次移除后 LCC 6 <= 6 |
| `EI_s1` | ✅ 可用 | 22/60 | 0.01 s | n=60，22/60 次移除后 LCC 5 <= 6 |
| `EI_s2` | ✅ 可用 | 28/60 | 0.01 s | n=60，28/60 次移除后 LCC 6 <= 6 |
| `GDM` | ⚠️ 缺资产 | — | — | 缺少 network_dismantling/GDM/models_newpg/gdm_nx_best.pth —— 下载 GDM 发布权重（该路径被 .gitignore 排除） |
| `GDM+R` | ⚠️ 缺资产 | — | — | 缺少 network_dismantling/GDM/models_newpg/gdm_nx_best.pth —— 下载 GDM 发布权重（该路径被 .gitignore 排除） |
| `GND` | ✅ 可用 | 26/60 | 0.07 s | n=60，26/60 次移除后 LCC 6 <= 6 |
| `GraphCLIP` | ✅ 可用 | 33/60 | 10.29 s | n=60，33/60 次移除后 LCC 6 <= 6 |
| `MIND` | ✅ 可用 | 20/60 | 6.61 s | n=60，20/60 次移除后 LCC 5 <= 6 |
| `NIRM` | ✅ 可用 | 25/60 | 5.42 s | n=60，25/60 次移除后 LCC 6 <= 6 |
| `TAD` | ✅ 可用 | 34/60 | 0.01 s | n=60，34/60 次移除后 LCC 4 <= 6 |
| `betweenness` | ✅ 可用 | 25/60 | 0.01 s | n=60，25/60 次移除后 LCC 3 <= 6 |
| `brute_force` | ✅ 可用 | 5/12 | 0.06 s | n=12，5/12 次移除后 LCC 1 <= 1 |
| `degree` | ✅ 可用 | 28/60 | 0.00 s | n=60，28/60 次移除后 LCC 3 <= 6 |
| `eigenvector` | ✅ 可用 | 31/60 | 0.01 s | n=60，31/60 次移除后 LCC 5 <= 6 |
| `entanglement_large` | ✅ 可用 | 25/60 | 0.17 s | n=60，25/60 次移除后 LCC 4 <= 6 |
| `entanglement_mid` | ✅ 可用 | 25/60 | 0.17 s | n=60，25/60 次移除后 LCC 6 <= 6 |
| `entanglement_small` | ✅ 可用 | 29/60 | 0.17 s | n=60，29/60 次移除后 LCC 3 <= 6 |
| `pagerank` | ✅ 可用 | 24/60 | 0.01 s | n=60，24/60 次移除后 LCC 6 <= 6 |
| `random` | ✅ 可用 | 41/60 | 0.00 s | n=60，41/60 次移除后 LCC 6 <= 6 |
| `vertex_entanglement` | ✅ 可用 | 27/60 | 0.30 s | n=60，27/60 次移除后 LCC 3 <= 6 |

## 未接入统一接口的算法

| 目录 | 原因 |
|---|---|
| `network_dismantling/FINDER_ND` | 需要 TensorFlow 1.x + Python 3.7（独立 conda 环境 `finder_tf`），权重 `models/nrange_30_50_iter_78000.ckpt` 未随仓库分发 |
| `network_dismantling/decycler` | C++/Boost 的 Min-Sum + BP，纯 Python 版本慢 2–3 个数量级，未接入 |

## 复现

```bash
python scripts/audit_methods.py                 # 全量体检，写回本文件
python scripts/audit_methods.py --one GND       # 单方法（JSON 输出）
```

CI 的 `CI.exe` 与 GDM 权重、GraphCLIP 产物、AutoSND 凭据都不在仓库里，缺哪一项按上表“说明”列准备即可；准备完重跑体检会变成 ✅。

