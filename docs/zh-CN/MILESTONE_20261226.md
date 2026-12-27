# Inkling-Turbo 里程碑 1 记录（2026-12-26）

[English](../en/MILESTONE_20261226.md) | [繁體中文](../zh-TW/MILESTONE_20261226.md) | **简体中文**

> **目的**：以 Commit `18ef9bf` 在 Apple M5 24 GB 本机端完成的高并发多人引擎、Metal 4 NAX 分页注意力、Stage 1 零损优化与 Stage 2 Draft v4（4-bit QAT + 64K 混合实证双语短表）实测成果为基线，作为后续 Route 3A（`mix18` + `VPT=8`）的精确对照组。

---

## 一、系统现状快照

| 项目 | 配置／版本 | 备注 |
|---|---|---|
| **Git Commit** | `main` @ `18ef9bf` | 前一基线：`58d0cec`（高并发引擎＋Stage 1）、`279bf5a` / `5aaf88f`（Stage 2 蒸馏管线） |
| **目标模型** | `VisualInference/Inkling-2-Mini-MLX-3bit`（`11.08 GiB`） | 基于 Apache-2.0 `thinkingmachines/Inkling-2-Mini`（26.4B-A3.4B Looped MoE，48 逻辑层） |
| **运行期参数** | `dense_bits=4`, `head_bits=4`, `moe_top_k=5`, `moe_core_top_k=3` | 256K `global_kv=k8v4` + `sparse_budget=4096` |
| **草稿模型** | `models/inkling2-dflash2-zhtw`（Stage 2 Draft v4，4-bit QAT） | `989,975,616 B`（SHA256 `08008414905fb13d`），加载 `0.16s` / `0.416 GiB` |
| **草稿词表短表** | `shortlist_empirical.npy`（65,536 混合实证双语短表） | 验证端永远使用完整 `200,058` 词表（严格 0.00% 精度损耗） |
| **单元与集成测试** | `pytest tests/ -q`：**`131 passed, 2 skipped, 0 failed`** | 覆盖分页 KV 位一致性、断线零僵尸、短表映射、`M=1..16` 验证 |
| **云端 Colab 状态** | **0 个运行中 Runtime**（已 `delete_runtime`） | 两轮 L4 累计耗约 `~5.8–6.2 CU` |

---

## 二、核心实测对比

### 1. 多代理高并发引擎（Apple M5 24 GB）

| 测试场景 | 改动前（4 Agents） | 里程碑 1（4 Agents） | 提升幅度 | 15 Agents 突发 |
|---|---:|---:|---:|---:|
| **整套总耗时（Wall）** | `106.03 s` | **`38.98 s`** | **2.72× 更快** | `24.58 s`（`thundering_herd` `19.23 s`） |
| **`thundering_herd` 总吞吐** | `12.70 tok/s` | **`25.89 tok/s`** | **2.04×** | **`49.93 tok/s`**（15/15 `200 OK`） |
| **`multi_turn` 总耗时 / 吞吐** | `37.48 s` / `17.08 tok/s` | **`11.93 s` / `53.64 tok/s`** | **3.14× 吞吐** | — |
| **`multi_turn` TTFT p50** | `12,169 ms` | **`1,083 ms`** | **11.2× 更低** | `6,977 ms` |
| **`mixed_hol` 短请求 TTFT p50** | `29,061 ms` | **`623 ms`** | **46.6× 更低** | — |
| **`chaos` 断线清理耗时** | `12.02 s` | **`1.36 s`** | **8.8× 更快** | `5.35 s`（残留槽位／钉页／错误皆为 `0`） |
| **Radix Prefix 缓存节省** | `25,074 tok` | `25,260 tok` | 稳定命中 | **`33,600 tok`**（15/15 命中） |
| **Metal 内存峰值** | `15.425 GiB` | **`14.546 GiB`** | `-0.88 GiB` | **`14.546 GiB`**（零 OOM / 零 Swap） |

### 2. Stage 2 Draft v4 温控交错 A/B（`dflash2_v4_ab.json`）

| 评估分组（M5 24 GB，8 场景） | Draft v3（200K） | Draft v4（200K） | **Draft v4 + 64K 短表** | 相比 v3 提升 |
|---|---:|---:|---:|---:|
| **Thinking（4 场景）** | `52.73 tok/s` (`τ=2.830`) | `52.55 tok/s` (`τ=2.792`) | **`56.52 tok/s` (`τ=2.922`)** | **`+7.19%`** |
| **Non-Thinking（4 场景）** | `54.68 tok/s` (`τ=3.555`) | `56.84 tok/s` (`τ=3.658`) | **`58.00 tok/s` (`τ=3.652`)** | **`+6.07%`** |
| **综合平均（8 场景）** | `53.70 tok/s` (`τ=3.193`) | `54.70 tok/s` (`τ=3.225`) | **`57.26 tok/s` (`τ=3.287`)** | **`+6.63%`** |

### 3. 无损精度回归验证
- **10 题标准回归**：`10/10`
- **30 题进阶鉴别**：`24/30`（均速 `62.59 tok/s`，`+10.27%`）
- **Greedy 位一致性**：`base == v4: True`

---

## 三、已知限制（推进 Route 3A 动机）
- 30 题中的 6 题失分（含 `Z02` 简体渗漏与 `C03/L02/L04/J02/Z03`）源于旧 3-bit 目标模型与 `k5_core3` 剪枝，与 Draft v4 无关。
- `FermionResearch/Neutrino-2` 采用专有格式（`neutrino-2-mac.weights`，`131K` 上限）且受 Fermion 1.1 限制，无法直接接入 MLX 或用于蒸馏。
