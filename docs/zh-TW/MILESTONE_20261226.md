# Inkling-Turbo 里程碑紀錄（2026-12-26）

[English](../en/MILESTONE_20261226.md) | **繁體中文** | [简体中文](../zh-CN/MILESTONE_20261226.md)


> **目的**：以 2026-12-25 改動前狀態為基準，完整記錄截至今日（Commit `18ef9bf`）於 Apple M5 24 GB 本機端完成的高併發多人引擎、Metal 4 NAX 分頁注意力、Stage 1 零損優化與 Stage 2 Draft v4（4-bit QAT + 64K 混合實證雙語短表）之實測成果、版本雜湊與未完待續路線，作為後續「方案 3A（GPTQ+AWQ 混合 2/3-bit）」與「方案 3B（2.0–2.2 bpw Trellis/QTIP + Metal 4 核）」的精準對照基準線。

---

## 一、系統現況快照（Baseline Snapshot）

| 項目 | 現行配置／版本 | 備註 |
|---|---|---|
| **Git 分支與 Commit** | `main` @ `18ef9bf`（已推送至 `origin/main`） | 前一基準：`58d0cec`（高併發引擎＋Stage 1）、`279bf5a` / `5aaf88f`（Stage 2 蒸餾管線） |
| **主模型（Target）** | `VisualInference/Inkling-2-Mini-MLX-3bit`（`11.08 GiB`） | 基於 Apache-2.0 `thinkingmachines/Inkling-2-Mini`（26.4B-A3.4B Looped MoE，48 邏輯層） |
| **主模型執行期參數（`.env`）** | `dense_bits=4`, `head_bits=4`, **`moe_top_k=5`, `moe_core_top_k=3`** | 目前仍啟用 MoE 動態專家剪枝（`k5_core3`）換取單步速度；256K `global_kv=k8v4` + `sparse_budget=4096` |
| **草稿模型（Draft）** | **`models/inkling2-dflash2-zhtw`（Stage 2 Draft v4，4-bit QAT）** | `989,975,616 B`（SHA256 `08008414905fb13d`），載入 `0.16s` / `0.416 GiB`；舊版備份於 `models/inkling2-dflash2-zhtw-v3` 與 `v2` |
| **草稿詞表短表** | **`shortlist_empirical.npy`（65,536 混合實證雙語短表）** | 預設 `INKLING_DRAFT_SHORTLIST_SIZE=65536`；驗證端永遠使用完整 200,058 詞表（嚴格 0.00% 精度損耗） |
| **本機 App 狀態** | ``Inkling Turbo Console.app`` | 與工作區 `Inkling Turbo Console.app` `diff -rq` 完全一致，含單人極速／多人共用主開關 |
| **單元與整合測試** | `pytest tests/ -q`：**`131 passed, 2 skipped, 0 failed`** | 覆蓋分頁 KV 位元一致性、斷線零殭屍、短表映射、M=1..16 驗證、多代理閘道等 |
| **雲端 Colab 狀態** | **0 個執行中 Runtime**（已 `delete_runtime`） | 累計兩輪 L4 耗約 `~5.8–6.2 CU`（佔 Colab Pro 100 CU 約 6%） |

---

## 二、核心實測對比（改動前基準 vs 現況里程碑）

### 1. 多代理高併發引擎（Apple M5 24 GB，實測檔：`multi_agent_baseline.json` vs `multi_agent_after_4a.json` & `multi_agent_after_15a.json`）

核心改造：實作 `paged_k8v4_dequantize` 並將 Apple M5 Metal 4 NAX Tensor Cores（`band_attention_nax`）接入 `Attention._call_paged`（48 邏輯層、2,316 tokens 與 SWA 環形繞回均驗證 `0.0` 位元等價）；雙層零殭屍斷線取消（AsyncGateway `finally` + Engine `MSG_PEEK`）；累計 `prefix_saved_tokens` 與共享父節點 `BoundarySnapshot` LRU 保護。

| 測試場景（M5 24 GB） | 改動前基準（4 Agents） | 現況里程碑（4 Agents） | 提升幅度 | 現況 15 Agents 極限突發 |
|---|---:|---:|---:|---:|
| **整套總耗時（Wall）** | `106.03 s` | **`38.98 s`** | **2.72× 更快** | `24.58 s`（`thundering_herd` `19.23 s`） |
| **`thundering_herd` 總吞吐** | `12.70 tok/s` | **`25.89 tok/s`** | **2.04×** | **`49.93 tok/s`**（15/15 全部 `200 OK`） |
| **`multi_turn` 總耗時 / 吞吐** | `37.48 s` / `17.08 tok/s` | **`11.93 s` / `53.64 tok/s`** | **3.14× 吞吐** | — |
| **`multi_turn` 首字延遲 p50** | `12,169 ms` | **`1,083 ms`** | **11.2× 更低** | `6,977 ms`（15 併發排隊） |
| **`mixed_hol` 短請求 TTFT p50** | `29,061 ms` | **`623 ms`** | **46.6× 更低** | — |
| **`chaos` 斷線清理耗時** | `12.02 s` | **`1.36 s`** | **8.8× 更快** | `5.35 s`（殘留槽位 / 釘頁 / 錯誤皆為 `0`） |
| **Radix Prefix 快取節省** | `25,074 tok` | `25,260 tok` | 穩定命中 | **`33,600 tok`**（15/15 全部命中） |
| **Metal 記憶體峰值** | `15.425 GiB` | **`14.546 GiB`** | `-0.88 GiB` | **`14.546 GiB`**（零 OOM / 零 Swap） |

### 2. Stage 2 Draft v4（4-bit QAT + 64K 混合實證雙語短表）溫控交錯 A/B（`dflash2_v4_ab.json`）

針對 `017e5f62` 診斷出的 6 項草稿蒸餾缺陷全數修復（Target-Matched 3-bit MoE + 4-bit Dense 特徵抽取、36 層 4-bit affine gs=64 STE QAT + FP32 Master Weights、Student-Top8 ∪ Teacher-Top16 + Markov Scheduled Sampling、密集 4-Anchor 分層取樣、EMA 權重＋抗遺忘 L2 正則、混合實證雙語 64K 短表），於 Colab L4 訓練 1,600 steps（納入 100 筆本機 M5 實跑 deployed 3-bit on-policy 軌跡，Step 1400 達最佳 `val_loss 3.063 → 2.742`、`zh_t1 +12.3%`）。

| 評估分組（M5 24 GB，8 場景） | Draft v3（200K） | Draft v4（200K） | **Draft v4 + 64K 短表（正式預設）** | 相比 v3 提升 |
|---|---:|---:|---:|---:|
| **Thinking（4 場景）** | `52.73 tok/s` (`τ=2.830`) | `52.55 tok/s` (`τ=2.792`) | **`56.52 tok/s` (`τ=2.922`)** | **`+7.19%`** |
| **Non-Thinking（4 場景）** | `54.68 tok/s` (`τ=3.555`) | `56.84 tok/s` (`τ=3.658`) | **`58.00 tok/s` (`τ=3.652`)** | **`+6.07%`** |
| **綜合平均（8 場景）** | `53.70 tok/s` (`τ=3.193`) | `54.70 tok/s` (`τ=3.225`) | **`57.26 tok/s` (`τ=3.287`)** | **`+6.63%`** |

### 3. 無損精度回歸驗證（`dflash2_v4_accuracy_10.json` & `dflash2_v4_accuracy_30.json`）

| 評測套件 | 既有基線（Phase 9 / Draft v3） | **本里程碑（Draft v4 + 64K 短表）** | 說明 |
|---|---|---|---|
| **10 題標準回歸** | `10/10` | **`10/10`** | 100% 零損通過 |
| **30 題進階鑑別** | `24/30`（均速 `56.76 tok/s`） | **`24/30`（均速 `62.59 tok/s`，`+10.27%`）** | Hard `10/10`、Math `6/6`、4K–9.6K 長上下文 `4/4`；Code/JSON 峰值 `94–100.8 tok/s` |
| **Greedy 位元一致性** | — | **`base == v4: True`** | 與 1-token 自迴歸主模型逐 token 完全一致 |

---

## 三、已知限制與下一階段目標（為何推進方案 3A / 3B）

1. **主模型仍使用 3-bit (`11.08 GiB`) + `k5_core3` 剪枝**：
   - 30 題中的 6 題失分（含 `Z02` 簡體滲漏與 `C03/L02/L04/J02/Z03`）源自主模型本體與 `k5_core3` 剪枝，與 Draft v4 無關。
   - **目標**：透過離線高精度量化（方案 3A 混合 2/3-bit `~8.2–8.9 GiB` → 方案 3B 2.0–2.2 bpw Trellis/QTIP `~5.5–6.5 GiB`）取消 `k5_core3` 專家剪枝（恢復全 `k8` 專家），同時把權重頻寬砍半、讓 24 GB 筆電釋出 `3–5 GiB` 給多人併發 KV Pool，並將 30 題精度從 `24/30` 往 `27–29/30` 推進。
2. **`FermionResearch/Neutrino-2` 架構相容性確認**：
   - 經檢視 HF 官方 `WEIGHTS_MANIFEST.json` 與 `config.json`，`Neutrino-2` 採用專屬二進位檔 `neutrino-2-mac.weights`（`4.84 GB`，`model_type: "neutrino2"`, `library_name: "fermion"`, `max_position_embeddings: 131072`），非標準 MLX `safetensors`，無法直接掛載進 `inkling-turbo` 的 MLX 多人分頁 KV 引擎，且受 `Fermion Community License 1.1` §4.1 限制不得作為蒸餾來源。
   - 同步發現 Hugging Face 上已有 Apache-2.0 衍生 MLX 量化參考（如 `netprojects/Inkling-2-Mini-LayerFit-MLX-2.5bit`、`araysuter/Inkling-2-Mini-MLX-mixed-2bit`），可作為我們執行方案 3A / 3B 前的快速架構驗證或基準對照組。
