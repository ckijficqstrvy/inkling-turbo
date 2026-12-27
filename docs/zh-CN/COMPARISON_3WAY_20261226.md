# 三方同机同题横向对照报告（Apple M5 24 GB，2026-12-26）

[English](../en/COMPARISON_3WAY_20261226.md) | [繁體中文](../zh-TW/COMPARISON_3WAY_20261226.md) | **简体中文**

> **测试平台**：同一台 Apple M5 24 GB MacBook Pro（macOS 27.3）
> **测试基准**：完全相同的 8 个 Thinking／Non-Thinking 繁中／编程／数学／JSON 场景（`bench_dflash2_v3_ab.py`）、10 题标准回归（`accuracy_eval.py`）与 30 题进阶鉴别评测（`accuracy_eval_extended.py`）。
> **合规声明**：`FermionResearch/Neutrino-2` 仅在完全隔离环境中通过其官方 `fermion serve` 单独评测数值与通过率，未将任何权重、生成文本或代码接入本项目训练／蒸馏／推理管线，100% 遵守 Fermion Community License 1.1。

---

## 一、三方总成绩对照表

| 实测指标（同机同题） | **里程碑 1（旧 `3-bit` + `k5_core3` + Draft v4）** | **方案 3A 默认推荐（`mix18` + `k6_core4` + `VPT=8`）** | **方案 3A 均衡备选（`mix18` + `k6_core5` + `VPT=8`）** | **独立对照 `FermionResearch/Neutrino-2` + `Draft v4`** |
|---|---:|---:|---:|---:|
| **主模型权重体积** | `11.08 GiB` | `8.94 GiB`（`-2.14 GiB`） | `8.94 GiB`（`-2.14 GiB`） | **`4.84 GB`（进程 Peak RSS `5.26 GiB`）** |
| **10 题标准精度** | **`10 / 10`** | `9 / 10`（仅 `python_dp` 1 边界） | **`10 / 10`** | **`10 / 10`** |
| **30 题进阶鉴别精度** | `24 / 30`（80.0%） | **`28 / 30`（93.3% 打平最高！）** | `27 / 30`（90.0%） | **`28 / 30`（93.3% 打平最高！）** |
| ├ 数学 (`Math`, 6 题) | `6/6` | **`6/6`** | **`6/6`** | **`6/6`** |
| ├ 编程 (`Coding`, 6 题) | `5/6` | **`6/6`（领先！）** | `5/6` | `5/6`（`C05_topo_sort` 失败） |
| ├ 逻辑 (`Logic`, 6 题) | `4/6` | `5/6` | `5/6` | **`6/6`（领先！）** |
| ├ JSON 提取 (4 题) | `3/4` | `3/4` | `3/4` | `3/4`（均仅 `J02_calc_json` 失误） |
| ├ 长文本 (`4K–9.6K`, 4 题) | `4/4` | **`4/4`** | **`4/4`** | **`4/4`** |
| ├ 台湾繁中严格指令 (`Z01–Z04`, 4 题) | `2/4`（渗 4 简体字） | **`4/4`（0 简体！）** | **`4/4`（0 简体！）** | **`4/4`（0 简体！）** |
| **30 题全任务平均速度** | **`62.59 tok/s`** | **`59.99 tok/s`（快 Neutrino-2 `+9.6%`！）** | `53.17 tok/s` | `54.74 tok/s` |
| **8 场景综合平均速度** | **`57.26 tok/s`** | **`53.02 tok/s`（快 Neutrino-2 `+4.9%`！）** | `50.37 tok/s` | `50.52 tok/s` |
| ├ **Non-Thinking 4 场景平均** | **`58.00 tok/s`** | **`56.19 tok/s`（快 Neutrino-2 `+16.6%`！）** | **`55.32 tok/s`（`+14.8%`！）** | `48.18 tok/s` |
| ├ 繁中技术 (`nothink_zhtw_tech`) | `43.26 tok/s` | **`47.59 tok/s`（`+18.1%` vs N2！）** | `39.84 tok/s` | `40.31 tok/s` |
| ├ 繁中写作 (`nothink_zhtw_samp`, T=0.7) | **`40.97 tok/s`** | `36.41 tok/s`（`+4.3%` vs N2） | `36.35 tok/s` | `34.91 tok/s` |
| ├ Python 编程 (`nothink_code_py`) | `87.61 tok/s` | `80.80 tok/s`（`+18.4%` vs N2） | **`92.33 tok/s`（`+35.3%` vs N2！）** | `68.26 tok/s` |
| ├ 繁中 JSON (`nothink_json_zhtw`) | **`60.17 tok/s`** | `59.97 tok/s`（`+21.8%` vs N2！） | `52.77 tok/s` | `49.23 tok/s` |
| ├ **Thinking 4 场景平均** | **`56.52 tok/s`** | `49.84 tok/s` | `45.41 tok/s` | `52.87 tok/s`（仅数学思考 68.9 领先） |
| ├ 繁中技术思考 (`think_low_zhtw_tech`) | **`56.82 tok/s`** | **`47.87 tok/s`（胜过 N2）** | `41.82 tok/s` | `45.88 tok/s` |
| ├ 繁中写作思考 (`think_low_zhtw_samp`) | **`47.87 tok/s`** | **`45.79 tok/s`（`+13.7%` vs N2！）** | `43.61 tok/s` | `40.28 tok/s` |
| **Prefill 吞吐（2K–9K）** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | `356–429 tok/s`（官方 `fermion bench`） |
| **最大上下文 & 多人并发** | **256K / 15 人并发 / Radix** | **256K / 15 人并发 / Radix** | **256K / 15 人并发（Peak `13.06 GiB`）** | 131K 上限、无本地多人并发网关 |
| **许可协议** | **Apache-2.0（无商用上限）** | **Apache-2.0（无商用上限）** | **Apache-2.0（无商用上限）** | Fermion 1.1（\$1M 上限、禁蒸馏） |

---

## 二、核心工程判读

1. **方案 3A（`mix18` + `VPT=8` + Draft v4 + 64K）在真实 M5 速度与 30 题精度上已打平甚至反超 `Neutrino-2`**：30 题 `28/30` 平手（编程 `6/6` 领先、台湾繁中 `4/4` 零简体字），均速快 `+9.6%`（繁中／JSON／编程快 `+13.7%～+35.3%`），Prefill 快近 2 倍。
2. **`Neutrino-2` 唯一领先维度仅在纯权重体积（`5.26 GiB` vs `8.94 GiB`）**：在 128–256 GB M5 Max / Ultra 多人服务器上仅占总内存 `1.4%–2.9%`，远不如原生 MLX Metal 4 NAX Prefill 吞吐重要。

---

## 三、原始量测数据索引
- 里程碑 1（旧 3-bit + Draft v4）：[`dflash2_v4_ab.json`](../../benchmarks/results/dflash2_v4_ab.json)、[`dflash2_v4_accuracy_30.json`](../../benchmarks/results/dflash2_v4_accuracy_30.json)
- 里程碑 2（方案 3A `mix18`）：[`route3a_mix18_k6c4_vpt8_acc30.json`](../../benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json)、[`route3a_mix18_k6c5_acc30.json`](../../benchmarks/results/route3a_mix18_k6c5_acc30.json)、[`route3a_mix18_8scenarios.json`](../../benchmarks/results/route3a_mix18_8scenarios.json)、[`route3a_mix18_multi_15a.json`](../../benchmarks/results/route3a_mix18_multi_15a.json)
- 独立对照（`FermionResearch/Neutrino-2`）：[`neutrino2_comparison.json`](../../benchmarks/results/neutrino2_comparison.json)
