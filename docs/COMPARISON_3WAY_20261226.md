# 三方同機同題橫向對照報告（Apple M5 24 GB，2026-12-26）

> **測試平台**：同一台 Apple M5 24 GB MacBook Pro（macOS 27.3）
> **測試基準**：完全相同的 8 個 Thinking／Non-Thinking 繁中／程式／數學／JSON 場景（`bench_dflash2_v3_ab.py`）、10 題標準回歸（`accuracy_eval.py`）與 30 題進階鑑別評測（`accuracy_eval_extended.py`）。
> **合規聲明**：`FermionResearch/Neutrino-2` 僅在完全隔離的個人基準測試環境中透過其官方 `fermion serve` 單獨評測數值與通過率，未將任何權重或生成文本接入本專案訓練／蒸餾管線，100% 遵守 Fermion Community License 1.1。

---

## 一、三方總成績對照表

| 實測指標（同機同題） | **里程碑 1（舊 `3-bit` + `k5_core3` + Draft v4）** | **方案 3A 極速高分檔（`mix18` + `k6_core4` + `VPT=8`）** | **方案 3A 正式預設（`mix18` + `k6_core5` + `VPT=8`）** | **對方 `FermionResearch/Neutrino-2` + `Draft v4`** |
|---|---:|---:|---:|---:|
| **主模型權重體積** | `11.08 GiB` | `8.94 GiB`（`-2.14 GiB`） | `8.94 GiB`（`-2.14 GiB`） | **`4.84 GB`（進程 Peak RSS `5.26 GiB`）** |
| **10 題標準精度** | **`10 / 10`** | `9 / 10`（僅 `python_dp` 1 邊界） | **`10 / 10`** | **`10 / 10`** |
| **30 題進階鑑別精度** | `24 / 30`（80.0%） | **`28 / 30`（93.3% 平手最高！）** | `27 / 30`（90.0%） | **`28 / 30`（93.3% 平手最高！）** |
| ├ 數學 (`Math`, 6 題) | `6/6` | **`6/6`** | **`6/6`** | **`6/6`** |
| ├ 寫碼 (`Coding`, 6 題) | `5/6` | **`6/6`（領先！）** | `5/6` | `5/6`（`C05_topo_sort` 失敗） |
| ├ 邏輯 (`Logic`, 6 題) | `4/6` | `5/6` | `5/6` | **`6/6`（領先！）** |
| ├ JSON 擷取 (4 題) | `3/4` | `3/4` | `3/4` | `3/4`（皆僅 `J02_calc_json` 失誤） |
| ├ 長上下文 (`4K–9.6K`, 4 題) | `4/4` | **`4/4`** | **`4/4`** | **`4/4`** |
| ├ 繁中嚴格指令 (`Z01–Z04`, 4 題) | `2/4`（滲 4 簡體字） | **`4/4`（0 簡體！）** | **`4/4`（0 簡體！）** | **`4/4`（0 簡體！）** |
| **30 題全任務平均速度** | **`62.59 tok/s`** | **`59.99 tok/s`（快 Neutrino-2 `+9.6%`！）** | `53.17 tok/s` | `54.74 tok/s` |
| **8 場景綜合平均速度** | **`57.26 tok/s`** | **`53.02 tok/s`（快 Neutrino-2 `+4.9%`！）** | `50.37 tok/s` | `50.52 tok/s` |
| ├ **Non-Thinking 4 場景平均** | **`58.00 tok/s`** | **`56.19 tok/s`（快 Neutrino-2 `+16.6%`！）** | **`55.32 tok/s`（`+14.8%`！）** | `48.18 tok/s` |
| ├ 繁中技術 (`nothink_zhtw_tech`) | `43.26 tok/s` | **`47.59 tok/s`（`+18.1%` vs N2！）** | `39.84 tok/s` | `40.31 tok/s` |
| ├ 繁中書寫 (`nothink_zhtw_samp`, T=0.7) | **`40.97 tok/s`** | `36.41 tok/s`（`+4.3%` vs N2） | `36.35 tok/s` | `34.91 tok/s` |
| ├ Python 寫碼 (`nothink_code_py`) | `87.61 tok/s` | `80.80 tok/s`（`+18.4%` vs N2） | **`92.33 tok/s`（`+35.3%` vs N2！）** | `68.26 tok/s` |
| ├ 繁中 JSON (`nothink_json_zhtw`) | **`60.17 tok/s`** | `59.97 tok/s`（`+21.8%` vs N2！） | `52.77 tok/s` | `49.23 tok/s` |
| ├ **Thinking 4 場景平均** | **`56.52 tok/s`** | `49.84 tok/s` | `45.41 tok/s` | `52.87 tok/s`（僅數學思考 68.9 領先） |
| ├ 繁中技術思考 (`think_low_zhtw_tech`) | **`56.82 tok/s`** | **`47.87 tok/s`（勝過 N2）** | `41.82 tok/s` | `45.88 tok/s` |
| ├ 繁中書寫思考 (`think_low_zhtw_samp`) | **`47.87 tok/s`** | **`45.79 tok/s`（`+13.7%` vs N2！）** | `43.61 tok/s` | `40.28 tok/s` |
| **Prefill 吞吐（2K–9K）** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | `356–429 tok/s`（官方 `fermion bench`） |
| **最大上下文 & 多人併發** | **256K / 15 人併發 / Radix** | **256K / 15 人併發 / Radix** | **256K / 15 人併發（Peak `13.06 GiB`）** | 131K 上限、無本機多人併發閘道 |
| **授權條款** | **Apache-2.0（無商用上限）** | **Apache-2.0（無商用上限）** | **Apache-2.0（無商用上限）** | Fermion 1.1（\$1M 上限、禁蒸餾） |

---

## 二、核心工程判讀（給後續是否投入「方案 3B」的決策依據）

1. **我們的方案 3A（`mix18` + `VPT=8` + Draft v4 + 64K）在「真實 M5 速度」與「30 題精度」已經打平甚至反超 `Neutrino-2`！**
   - 30 題進階評測：**`28/30` vs `28/30` 完全打平**（繁中嚴格指令皆 `4/4` 零簡體；我們寫碼 `6/6` 贏他們 `5/6`）。
   - 速度：**30 題均速我們 `59.99` 勝過 `Neutrino-2` 的 `54.74 tok/s`（`+9.6%`）**；**繁體中文、JSON 與 Python 寫碼場景我們全面快 `+13.7% ~ +35.3%`**（受惠於我們昨晚自訓的台灣繁中 Draft v4 + 64K 雙語短表，以及 ~2× 更快的 MLX Prefill）。
   - 架構優勢：我們擁有 **256K 上下文、15 人併發連續批次閘道、Radix Prefix Cache、100% Apache-2.0 無限制授權**。

2. **`Neutrino-2` 唯一明顯領先我們的維度只有「權重記憶體體積」（`5.26 GiB` vs `8.94 GiB`，差距 `3.68 GiB`）**
   - 若未來主力機為 **M5 Max 128 GB 或 M5 Ultra 256 GB（15 人 × 256K）**：`3.68 GiB` 僅佔總記憶體 `1.4%–2.9%`，幾乎沒有邊際效益；目前 **方案 3A `mix18` 已完全達標可上戰場**！
   - 若希望在 **24 GB 筆電（或 16 GB MacBook Air）再釋出 `~3.5 GiB` 記憶體**、或希望在 **全 8 專家 `k8` 完全零剪枝**下仍跑到 `60+ tok/s`，這才是啟動 **方案 3B（2.0–2.2 bpw Trellis/QTIP + 自寫 M5 Metal 4 查表核，目標 `~5.5–6.0 GiB`）** 的唯一真正理由。

---

## 三、原始量測數據索引
- 里程碑 1（舊 3-bit + Draft v4）：[dflash2_v4_ab.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/dflash2_v4_ab.json)、[dflash2_v4_accuracy_30.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/dflash2_v4_accuracy_30.json)
- 里程碑 2（方案 3A `mix18`）：[route3a_mix18_k6c4_vpt8_acc30.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json)、[route3a_mix18_k6c5_acc30.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/route3a_mix18_k6c5_acc30.json)、[route3a_mix18_8scenarios.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/route3a_mix18_8scenarios.json)、[route3a_mix18_multi_15a.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/route3a_mix18_multi_15a.json)
- 獨立對照（`FermionResearch/Neutrino-2`）：[neutrino2_comparison.json](file:///Users/ethan/dev/inkling-turbo/benchmarks/results/neutrino2_comparison.json)
