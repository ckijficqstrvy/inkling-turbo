# Inkling-Turbo

針對 **Apple Silicon（自 M5 24 GB 實測起跳，可無縫擴展至 M5 Max 128 GB / M5 Ultra 256 GB）· macOS 27.3 · Metal 4 MPP / MLX 0.32.5**，從第一性原理打造的 **Inkling-2-Mini（`inkling2_loop`：26.4B-A3.4B MoE + Looped Transformer）** 專用極速推論引擎、台灣繁體中文投機解碼管線、混合 2/3-bit 量化方案與 **256K 高併發多人服務系統**。

> [!TIP]
> **最新里程碑總覽（2026-12-27，`origin/main` @ `5c8afd9`）**：
> - **完整技術論文**：[`docs/PAPER_INKLING_TURBO_2026.md`](docs/PAPER_INKLING_TURBO_2026.md)
> - **完整專案進度與里程碑總帳**：[`docs/PROGRESS_LEDGER.md`](docs/PROGRESS_LEDGER.md)
> - **核心實測成就（Apple M5 24 GB）**：
>   - **Route 3A `mix18`（18 層 GPTQ+AWQ 2-bit + 6 核心敏感層 3-bit，權重 `8.94 GiB`）＋零尾數 `uint16_t` `VPT=8` 2-bit Metal 核 ＋ Stage 2 Draft v4（4-bit QAT + 64K 混合雙語短表）**：現役預設 **`k6_core4`** 達 30 題 **`28/30`（93.3%，台灣繁中 `4/4` 零簡體、寫碼 `6/6`、數學 `6/6`、長文 `4/4`）@ `59.99 tok/s`**（40 題合計與 `k6_core5` 同為 **`37/40`** 平手，每輪 `77.5 → 71.4 ms`）；`k6_core5`（`10/10`＋`27/30` @ `53.17 tok/s`）可選切回。
>   - **自動難度思考路由（Route A，`5c8afd9`）**：新增零 MLX [`effort_router.py`](src/inkling_turbo/effort_router.py)（`none`/`low`/`medium`/`high`、工具模式保底 `low`、連敗升級）、跨重啟 JSONL `routed_effort` 回填與 Gateway 512 筆 SHA-256 LRU `StickyEffortCache` 單調保護 Prefix KV Cache；日常短對話 6 題實測 **`1.63×` 提速（`16.95s → 10.39s`，省 54% tokens）**，控制台回覆下方即時顯示思考等級膠囊標籤，並修復 5 處內部 `none` 呼叫遭 `force_reasoning_effort` 覆蓋之自檢 bug。
>   - **三方同機對照（vs `FermionResearch/Neutrino-2`）**：30 題精度 **`28/30` 平手**、全任務平均解碼快 **`+9.6%`**（繁中／JSON／寫碼快 **`+14%～+35%`**）、長文 Prefill 快近 **2 倍**（`662–707` vs `356–429 tok/s`），且具備 **256K 上下文、多人連續批次閘道與 100% Apache-2.0 無限制授權**。
>   - **高併發 256K 多人服務引擎**：Hybrid Paged KV Pool（SWA 1024 + FWHT-128 `k8v4` + Quest 4K 稀疏注意力，`3.35 GiB / 位 256K`）＋ 64-tok Radix Prefix Tree 0-Copy 共享 ＋ `AsyncGateway`，實測 M5 24 GB 扛下 **20 人併發（40/40 請求 100% 通過、Peak `12.84 GiB` 零 OOM）**、一般人錯開甜蜜點 **6–8 人**（推演 M5 Max 128 GB **12–15 人**、M5 Ultra 256 GB **20–30 人 @ 44–92 tok/s**）。
>   - **自動化驗證**：`pytest tests/` **`136 passed, 2 skipped, 0 failed`**。

---

## 目錄

- [一、專案目的與前因後果](#一專案目的與前因後果)
- [二、第一性原理：Apple M5 Roofline 物理牆推導](#二第一性原理apple-m5-roofline-物理牆推導)
- [三、模型架構與整體推論管線](#三模型架構與整體推論管線)
- [四、Phase 0 → Phase 5 演進方法與核心做法](#四phase-0--phase-5-演進方法與核心做法)
- [五、實機完整測試數據（Phase 0–5 基線）](#五實機完整測試數據apple-m5-24-gb)
- [六、實測證偽／放棄方案與物理牆結論](#六實測證偽放棄方案與物理牆結論)
- [七、快速開始與 CLI 使用指南](#七快速開始與-cli-使用指南)
- [八、原生 Swift macOS 控制台與多協定 Agent / Magpie 閘道](#八原生-swift-macos-控制台與多協定-agent--magpie-閘道)
- [九、Phase 6–10 → Stage 1/2 → Route 3A：256K 高併發、Draft v4 與混合 2/3-bit 突破](#九phase-610--stage-12--route-3a256k-高併發draft-v4-與混合-23-bit-突破)
- [十、多人併發甜蜜點實測、三方對照與未來硬體配比](#十多人併發甜蜜點實測三方對照與未來硬體配比)
- [十一、專案結構、文件索引與自動化測試](#十一專案結構文件索引與自動化測試)

---

## 一、專案目的與前因後果

### 1. 為什麼要另起爐灶從零打造專用引擎？
本專案誕生於對 Thinking Machines Lab 開源模型 **Inkling-2-Mini**（架構代號 `inkling2_loop`）在單機 **Apple M5（24 GB 統一記憶體）** 上極限推論的系統性探索：

- 在上游預編譯推論引擎（**Strata `v0.2.24` / 引擎 `0.1.72`**）中，經過五輪完整系統調校（`SQ-10`、`--kv fp16 --draft off --chunk 1024`、`STRATA_METAL_SPIN=1`、`STRATA_INK_KEEP_MAPPED_PAGES=1`）後，M5 基礎版上的最佳基準成績停在：
  - 繁體中文日常（`t=1.0`）：**`32.7–32.9 tok/s`**
  - 寫碼（`t=0.2`）：**`32.8–32.9 tok/s`**
  - 數學（`t=0.0`）：**`32.3–32.5 tok/s`**
  - 9.6K 長文 Prefill / Decode：**`477.9 p/s`** / **`29.2–29.5 tok/s`**
  - 記憶體佔用 / 冷啟動：**`11.68–12.09 GiB`** / `0.61–0.78 s`
- **舊版自回歸草稿（DSpark）教訓**：開啟草稿後，低溫 JSON/Agent 雖能衝到 `39.4–42.5 tok/s`，但繁體中文接受率僅 `4–10%`，加上驗證樹開銷高達 `3.3–4×`，導致繁體中文反而暴跌至 **`18.6 tok/s`**，日常被迫關閉草稿。

單靠調整黑箱引擎的執行參數，無法改變「單 token 固定走完 48 邏輯層自回歸」的記憶體頻寬瓶頸。因此我們選擇 **Apple `MLX`（Metal 4 MPP 原生底座）＋ 自寫原生 Metal Custom Kernels（`mx.fast.metal_kernel`）**，實作專為 `inkling2_loop` 設計的 **四重加速架構**。

### 2. 核心工程目標與硬性紅線
1. **平台鎖定**：專注 **Apple M5（基礎版 24 GB Unified Memory、macOS 27.3、Metal 4）**，極大化統一記憶體零拷貝與硬體特性。
2. **速度突破目標**：以全場景突破 **`90 tok/s`** 為設計標的，同時透過實測誠實標定硬體 Roofline 邊界（包含繁中 `t=1.0`、寫碼 `t=0.2`、數學 `t=0.0`、JSON 結構化輸出、9.6K 長文 Decode）。
3. **記憶體紅線**：Peak Metal 常駐壓在 **`≤ 13–15 GiB`**（確保 24 GB Mac 日常多工零 Swap；避開 macOS 預設 ~17.76 GiB wired 上限）。
4. **精度與回歸紅線**：
   - 基礎實作通過數值對齊驗證（Parity Check）。
   - 所有量化與加速優化皆為可配置開關，並必須全程通過 **10 項自動化準確度回歸評測（`10 / 10 PASS`）** 與自動化 Perplexity / KL 散度量化檢驗。

---

## 二、第一性原理：Apple M5 Roofline 物理牆推導

在基礎版 Apple M5 上，推論瓶頸完全不在算力（Compute），而在**統一記憶體頻寬（Memory Bandwidth Bound）**：

1. **硬體頻寬天花板**：基礎版 Apple M5 的統一記憶體頻寬約 **`153 GB/s`**。
2. **結構性搬運放大（Looped Transformer + Fine-Grained MoE）**：
   - `Inkling-2-Mini` 實體僅有 24 層，但中間 12 層（Layers `6..17`）會循環執行 `3` 次：

$$\text{邏輯總層數} = \underbrace{6}_{\text{Prelude (0..5)}} + \underbrace{12 \times 3}_{\text{Core Loop (6..17)}} + \underbrace{6}_{\text{Coda (18..23)}} = 48 \text{ 邏輯層}$$

   - 每層包含 128 專家細粒度 MoE（每次啟動 `top-8`）、128 維 GQA、4-tap `sconv`、`attn_res` 與 rank-64 `message_gates`，等效單 token 活躍參數約 **`~5.4B`**。
   - 在 3-bit MoE ＋ 4-bit Dense/Head（或 `SQ-10` 平均 ~0.40 B/param）下，每吐出 1 個 token 至少需從 DRAM 搬運 **`~2.15–2.4 GB`** 權重與 KV Cache：

$$\text{單 token 100\% 理論頻寬極限} = \frac{153\ \text{GB/s}}{2.15\text{–}2.4\ \text{GB/tok}} \approx 64\text{–}71\ \text{tok/s}$$

3. **第一性原理推論**：
   - 上游引擎的 `32.9 tok/s` 已吃下約 50% 物理頻寬，考慮 kernel launch、MoE gather 非連續存取與循環殘差，純單 token 自回歸在實務上極限僅 `~33–45 tok/s`。
   - **唯一物理出路**：必須透過「**算子融合降 DRAM 往返** × **平行區塊草稿分攤專家權重讀取（DFlash 2 + Prompt Lookup）** × **Pass-Aware 循環路由精簡（`k5_core3`）**」，把每個 token 分攤的 DRAM 搬運量壓低到單 token 牆以下。

---

## 三、模型架構與整體推論管線

### 1. `Inkling-2-Mini`（`inkling2_loop`）關鍵規格
摘自模型規格（對應 `src/inkling_turbo/config.py`）：

| 模組 | 關鍵參數 | 實作影響 |
|---|---|---|
| **主幹** | `hidden_size=2304`, `num_hidden_layers=24`, `vocab_size=201024`（`unpadded=200058`）, `final_logit_softcapping=30.0` | `lm_head` 權重與 Softcap 需特化優化 |
| **Loop 結構** | `core_start=6`, `core_end=18`, `num_passes=3`, `gate_rank=64` | 共 48 次層訪問（40 次 SWA ＋ 8 次 Global） |
| **混合注意力** | `num_attention_heads=24`, `num_key_value_heads=8`, `head_dim=128`；20 物理層 SWA（`W=1024`）＋ 4 物理層 Global（層 5, 11, 17, 23） | 採零拷貝實體環形 SWA ＋ FP16 Global KV |
| **注意力細節** | `sconv_kernel_size=4`, `d_rel=16`, `rel_extent=1024`, `qk_l2_clip=22.6274`, `rel_l2_clip=8.0`, `use_value_norm_no_gamma=true`, `log_scaling_n_floor=8192`, `alpha=0.1` | 將散碎前處理併為單一 MSL Kernel |
| **深度殘差** | `n_layers_per_attn_res_block=6`, `attn_res_normalize_values=true` | 需維護跨層殘差歷史並在 speculation 失敗時同步回滾 |
| **MoE** | `n_routed_experts=128`, `num_experts_per_tok=8`, `intermediate_size=1152`, `mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0`, `route_scale=8.0`, `use_gate_bias=true` | 佔 ~90%+ DRAM 搬運，必須靠排序聚合與 Pass-Aware 裁剪壓縮 |
| **草稿特徵點** | `target_layer_ids = [5, 23, 41, 48]` | DFlash 2 從 4 個關鍵邏輯訪問點抽取條件隱藏狀態 |

### 2. 整體推論與驗證回滾流程

```mermaid
flowchart TD
    A["Input Prompt / Chat Template"] --> B["Chunked Prefill (NAX Flash band_attention_nax + Target 48 Visits)"]
    B --> C{"Decode Step"}
    C -->|"4->3->2-gram N-gram Match"| D1["Prompt Lookup (Zero Compute Draft <= 8 tok)"]
    C -->|"No Match & Active Spec"| D2["DFlash 2 Draft (K=8: Fused Trunk + Metal Top-16 & Path Select)"]
    C -->|"EWMA tau < threshold"| D3["Adaptive 1-Token Fallback (Fused Single-Token Decode)"]
    D1 --> E["48-Visit Target Verify (block L<=8)"]
    D2 --> E
    E -->|"Outer/Pass3: top-5 | Core Pass 1-2: top-3"| F["MLX Metal 4 NAX gather_qmm (sorted_indices=True) + SWA/Route Block Kernels"]
    F --> G["Compact Top-256 Exact Rejection Sampling"]
    G -->|"Partial / Full Match"| H["O(1) 4-State Rollback: Global KV / Ring SWA Overwritten Slots / sconv(k=4) / attn_res"]
    H --> I["Commit Accepted Tokens & Update Draft Features (Layers 5, 23, 41, 48)"]
    I --> C
    D3 --> J["Emit 1 Token (48 Visits, Single-Token Kernels)"]
    J --> C
```

---

## 四、Phase 0 → Phase 5 演進方法與核心做法

整個工程嚴格遵循「**先對齊數值，再寫算子融合、再疊加平行區塊草稿與 MoE 裁剪、最後以微秒級 Profiling 打穿瓶頸**」的紀律推進：

### Phase 0 — 純 MLX 底座、零拷貝環形快取與數值對齊
- **純文字選擇性載入**（`src/inkling_turbo/loader.py`）：跳過多模態 `vision_tower` 與不需要的 `mtp.safetensors`，將 `VisualInference/Inkling-2-Mini-MLX-3bit` 常駐權重壓在 **`11.593 GiB`**。
- **四狀態原子快取與回滾**（`src/inkling_turbo/cache.py`）：
  - `SinkRingKVCache`：針對 SWA 層實作實體長度固定 `W=1024` 的環形緩衝（避免 `mx.concatenate` 重配置）。
  - `SinkKVCache`：Global 層堅持使用原生 **FP16 KV Cache**（遵循實測教訓：M5 上軟體 FP8 KV 反而掉速 -29%）。
  - `ConvStateCache` 與 `attn_res` 狀態：搭配 `snapshot()` / `restore()` 確保任何分支推測都不會污染序列狀態。
- 建立統一的 **5 場景測速工具**（`benchmarks/speed_bench.py`）與 **10 項自動化準確度評測**（`benchmarks/accuracy_eval.py`）。

### Phase 1 (1a / 1b / 1c) — 權重融合、自寫 Metal 4 MSL Kernels 與 `d4h4` 量化
- **線性投影融合**：合併 Attention 的 `q_proj + k_proj + v_proj + r_proj + gate_proj (+ sink_proj)` 為單一 `qkvrg_proj`，合併 MLP `gate + up` 投影，並對 `lm_head` 套用 `@mx.compile` 的 `_softcap_logits`。
- **自寫 Metal 4 MSL 融合核**（`src/inkling_turbo/kernels/`）：
  - `conv.py`：`short_conv`（4-tap 環形短卷積）、`dynamic_conv`
  - `depth.py`：`depth_mix`、`attention_residual`、`message_gates`
  - `attention.py`：`attn_prep`、`swa_sconv_attn_prep_1tok`（合併 `sconv` 與 QK clip / Value norm / RoPE）、1-pass `ring_decode_attention_1pass_gated` 與 `full_decode_attention_1pass_gated`、`band_attention_nax`（Prefill 階段使用的 NAX Flash Attention）
  - `moe.py`：`route_decode`、`softcapped_swiglu_fused`、`combine_routes_sconv_1tok`
- **`d4h4` 執行期混合量化**：將 Attention Dense 投影與 `lm_head` 重壓為 `4-bit`（總權重 **`11.593 → 11.076 GiB`**）。單 token 解碼直接翻倍（`15.77 → 32.62 tok/s` 繁中、`16.35 → 35.11 tok/s` JSON），9.6K Prefill 衝上 **`556.2 p/s`**，全面追平並於 Prefill/Math/JSON 超越 Strata `0.1.72`，精度維持 **`10 / 10`**。

### Phase 2 — DFlash 2 平行區塊擴散草稿與 O(1) 驗證回滾
- **平行區塊草稿**（`src/inkling_turbo/dflash2.py`）：將 `incoai/Inkling-2-Mini-DFlash2`（4-bit trunk 僅佔 **`0.416 GiB`**）移植到 MLX，讀取目標模型第 `[5, 23, 41, 48]` 邏輯層特徵，單次平行前向提出 `block_size = 8` 個候選 token。
- **Ring SWA 覆寫槽 O(1) 原子保護**（`ring_verify_attention_gated` + `begin_verify`/`commit_verify`）：驗證長度 `L <= 8` 區塊時，寫入環形緩衝前會預存即將被覆蓋的舊 K/V 槽位；一旦部分 token 被拒絕，無需重算整個前綴即可 **O(1) 精準還原** Ring SWA、Global KV、`sconv(k=4)` 與 `attn_res` 四大狀態。
- **MoE 專家排序聚合**：直接使用 MLX 原生 Metal 4 NAX `gather_qmm(..., sorted_indices=True)` 按 Expert ID 聚合驗證批次（實測優於自寫純量 3-bit kernel，見負面實驗），JSON 一舉突破至 **`64.79 tok/s`**（`τ=7.36`）、Write Code **`40.88 tok/s`**（`τ=5.22`）。

### Phase 3A — Pass-Aware MoE 裁剪（`k5_core3`）與 Adaptive 1-Token Fallback
- **關鍵觀察（Looped Transformer 的層級路由差異）**：
  - 外層（Prelude `0..5`、Coda `18..23`）與循環最後一輪（Pass 3）路由分佈相對平坦，過度刪減專家會迅速傷害程式與數學邏輯；
  - 中間循環核心 Passes 1–2（Layers `6..17`，佔總層訪問量 50% 以上）路由高度尖銳，權重高度集中在極少數主專家。
- **`k5_core3`（`[5, 3, 3, 5, 5]`）非均勻裁剪策略**：Prelude / Pass 3 / Coda 維持 `top-5`，僅將循環核心 Passes 1–2 收斂為 `top-3`。在 8 組自動化帕累托校準中，`k5_core3` 成為唯一兼顧 **`10 / 10 PASS`** 與高吞吐的黃金點。
- **Adaptive Draft EWMA 防退化控制器**（`--adaptive-draft`）：當高溫繁中（`t=1.0`）的滑動接受長度 `τ` 低於損益平衡門檻（`2.3`）時，自動暫停 DFlash 2 並切換回 Phase 1 的 1-token Fused Decode，將繁中推論速度由 `14.34 tok/s` 拉回 **`41.17 tok/s`**（`+2.87×`），JSON 更衝上 **`97.46 tok/s`**。

### Phase 3B — 緊湊 Top-256 拒絕採樣、Zero-Sync Top-p 與 LoRA 自蒸餾管線
- **Compact Rejection Sampling**（`src/inkling_turbo/speculative.py`）：以 `_compact_topp_probs` ＋ `_compact_rejection_sample` 直接在 256 候選空間執行精確拒絕採樣，消除原本 `(1, 8, 200058)` 全詞表 `put_along_axis` 記憶體配置。
- **`@mx.compile` DFlash 2 計算簡化**：編譯 2-tap 動態卷積 `_dyn_conv2_compiled` 與 `_compiled_swiglu`。
- **Zero-Sync Top-p DRAM 略過**：支援 `--moe-top-p` 與 `--moe-pass3-k` 無 Host 同步動態控制權重加載，無損保持可調校彈性。
- **DFlash 2 LoRA 自蒸餾管線**（`scripts/distill_dflash2.py`）：實作「Teacher logits softcap 對齊（`cap=30`）、凍結 norm、實測驗證集 `val_tau` 早停閘門」的完整訓練與評估流程。

### Phase 4 & 4B — 瓶頸級自寫 Draft Metal Kernels 與分層 Prompt Lookup
透過 `benchmarks/profile_decode.py` 細顆粒拆解後，針對真正耗時熱點再下重手：
- **DFlash 2 路徑選擇核 6.5× 加速**（`src/inkling_turbo/kernels/draft.py`）：實作兩階段 `vocab_top16_fused` ＋ 單次啟動 `candidate_select_path_fused`，將 DFlash 2 `selector` 從 **`4.76 ms → 0.73 ms`**。
- **Draft Trunk 投影融合與共享 4-bit Head**：合併 `DFlashAttention.kv_proj` 與 `DFlashMLP.gate_up_proj`（`trunk: 5.89 ms → 3.79 ms`），整體 `Draft propose (L=8)` 從 **`13.01 ms → 5.73–5.84 ms`**。
- **多 Token 驗證融合核與預計算執行計畫**：
  - `combine_routes_sconv_block`（`src/inkling_turbo/kernels/moe.py`）
  - `swa_sconv_attn_prep_block`（`src/inkling_turbo/kernels/attention.py`，把 40 層 SWA 的 `k/v_sconv + attn_prep` 合併為單一核）
  - 預先快取 48 次訪問執行計畫（`_get_visit_plan`）與 Global Split-K 上限調校（`L>1` 限 16 blocks、`L=1` 限 32 blocks），`Target verify L=8` 最低壓至 **`59.03 ms`**。
- **改良 EWMA + 雙溫度 Warmup**：修正 Code 場景第 22 步誤觸 fallback 問題（達成 `fallback_1tok_tokens = 0`，寫碼推升至 **`66.02 tok/s`**、數學達 **`74.52 tok/s`**）。
- **零計算分層 `4→3→2-gram` Prompt Lookup**：直接在生成期從上下文擷取重複片語提出草稿，將 9.6K 長文 Decode 由 `31.53 tok/s` 大幅拉升至 **`42.87 tok/s`**（`τ=4.80`），Prefill 達 **`730.6 p/s`**。

### Phase 5 — 整合 `oMLX` 無損 Metal 4 / M5 MoE 核心與最佳化 Chunked Prefill
借鏡並改寫自開源推論引擎 [**oMLX v0.8.5**](https://github.com/jundot/omlx)（`Apache-2.0` 授權）專為 Apple Silicon 驗證區塊與 M5 NAX 打造的兩大 **100% 位元等價（Bit-Exact）無損核心**：
- **Verify L2 快取專家聚合核**（[`src/inkling_turbo/kernels/moe_verify.py`](src/inkling_turbo/kernels/moe_verify.py)，改寫自 `omlx/patches/moe_verify_gather.py`）：針對 `tokens > 1` 且總對數 `< 4 * num_experts` 的投機驗證區塊（`L <= 8`），以 `pair_order` 在 GPU 上穩定依專家排序調度 threadgroup，讓共用專家的輸出 tile 連續命中 L2 cache，並直接寫回未排序順序（省去 `_gather_sort` / 兩次 `argsort` / 複製 `[P, 1, K]` 張量）。實測與原生 `gather_qmm(..., sorted_indices=False)` **bit-exact**（`L=8, k=5` MoE 算子從 `1.883 ms → 1.496 ms`）。
- **M5 NAX 分段排序 MoE + `row_map` 原地讀取 + 融合 Softcapped SwiGLU Epilogue**（[`src/inkling_turbo/kernels/moe_nax.py`](src/inkling_turbo/kernels/moe_nax.py)，改寫自 `omlx/patches/m5_gather_qmm_nax.py` 與 `moe_routes.py`）：在 Prefill / 大批次階段透過 1-TG tile scan 切成單專家 `BM x 64` 瓦片交給 M5 NAX 矩陣單元運算，`row_map` 原地讀取 token 向量省去巨型激活複製，並加入專為 Inkling-2-Mini 客製的 softcapped SwiGLU epilogue（`EPI=4`），全程透過內建 Canary 自檢確保位元等價。
- **Chunked Prefill `chunk_size` 預設升級為 `2048`**，並修補基準與評測腳本正確傳遞 `runtime.chunk_size`；實測 `k5_core3` 下 9.6K Prefill 推升至 **`922.3 p/s`**（`+46.5%`）、JSON 衝上 **`122.15 tok/s`**（`+55.6%`）、Math **`74.03 tok/s`**、Code **`69.65 tok/s`**、9.6K Decode **`54.19 tok/s`**，且無損 `top-8` 與 `k5_core3` 雙雙維持 **`10 / 10 PASS`**。

---

## 五、實機完整測試數據（Apple M5 24 GB）

測試環境：**Apple M5（24 GB Unified Memory）· macOS 27.3 · MLX `0.32.5`**  
目標模型：`VisualInference/Inkling-2-Mini-MLX-3bit`（`11.593 GiB` → `d4h4` `11.076 GiB`）｜草稿模型：`incoai/Inkling-2-Mini-DFlash2`（4-bit trunk `0.416 GiB`）

### 1. Phase 0 → Phase 5 五大場景演進總表（對照 Strata `0.1.72`）

| 場景 | Strata `0.1.72` | Phase 0 | Phase 1c (`d4h4`) | Phase 2 (`b=8`) | Phase 3A (`k5_core3`) | Phase 4 (`k5_core3`) | **Phase 5 無損 `k8`** | **Phase 5 (`k5_core3`)** | Peak Metal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **繁中日常 (`t=1.0`)** | 32.7–32.9 tok/s | 15.77 | 32.62 | 14.34 (`τ=1.86`) | 41.17 (`τ=2.00`) | **41.40** (`τ=1.67`) | 31.70 (`τ=2.67`) | **39.89** (`τ=1.67`) | 11.92 GiB |
| **寫碼 (`t=0.2`)** | 32.8–32.9 tok/s | 16.54 | 32.85 | 40.88 (`τ=5.22`) | 62.16 (`τ=5.57`) | 66.02 (`τ=5.22`) | 52.36 (`τ=5.57`) | **69.65** (`τ=4.92`) | 11.92 GiB |
| **數學 (`t=0.0`)** | 32.3–32.5 tok/s | 15.69 | 34.48 | 39.38 (`τ=5.04`) | 65.38 (`τ=5.67`) | **74.52** (`τ=5.67`) | 30.90 (`τ=1.67`) | **74.03** (`τ=5.67`) | 11.93 GiB |
| **JSON 輸出 (`t=0.0`)** | — | 16.35 | 35.11 | 64.79 (`τ=7.36`) | 97.46 (`τ=7.27`) | 78.20 (`τ=7.18`) | 67.51 (`τ=6.23`) | **122.15** (`τ=7.18`) | 11.93 GiB |
| **9.6K 長文 Prefill** | 477.9 p/s | 197.0 | 556.2 | 525.4 | 715.9 | 730.6 p/s | **720.1 p/s** | **922.3 p/s** | 13.72–13.73 GiB |
| **9.6K 長文 Decode** | 29.2–29.5 tok/s | 13.14 | 22.04 | 29.71 (`τ=4.33`) | 31.53 (`τ=2.75`) | 42.87 (`τ=4.80`) | 49.03 (`τ=6.50`) | **54.19** (`τ=4.80`) | 13.72–13.73 GiB |
| **10 項精度評測** | Baseline | **10 / 10** | **10 / 10** | **10 / 10** | **10 / 10** | **10 / 10** | **10 / 10** | **10 / 10** | — |

> [!NOTE]
> 所有階段完整 JSON 與 Markdown 原始報告均保留於 [`benchmarks/results/`](benchmarks/results/)（包含 Phase 5 的 `phase5_lossless_k8`、`phase5_k5_core3` 與雙組 `10/10` 準確率報告）。Phase 5 透過 `oMLX` 無損算子融合＋`chunk_size=2048`，將核心 `k5_core3` 的 **JSON 推上 `122.15 tok/s`、寫碼推上 `69.65 tok/s`、9.6K 長文 Prefill 推進至 `922.3 p/s`、Decode 推進至 `54.19 tok/s`**，並使完全無剪枝的 **`k8` 長文表現（`720.1 p/s / 49.03 tok/s`）也大幅超越早期全部設定**。

### 2. 精度與數值退化實測（525 tokens 跨 4 領域，對照原生 Full-k8 基線）

為確認加速不靠「犧牲語意換速度」，我們針對完整輸出分佈進行 Teacher-forcing 逐 token 比對（`525 tokens`，涵蓋 `zh_tw` / `code` / `math` / `json`）：

| 配置 | Overall PPL (Δ%) | KL 散度 | Top-1 一致率 | Top-5 一致率 | Logit Cosine | 10 項回歸評測 |
|---|---:|---:|---:|---:|---:|---:|
| **原生 Full-k8（基線）** | **2.21** (0.00%) | 0.0000 | 100.0% | 100.0% | 1.0000 | **10 / 10 PASS** |
| **`d4h4 + k8`（僅 dense/head 4-bit + 無損草稿）** | **2.24** (+0.96%) | 0.0130 | 97.5% | 100.0% | 0.9944 | **10 / 10 PASS** |
| **`d4h4 + k5_core3`（Phase 4 推薦設定）** | **2.33** (+5.01%) | 0.0935 | 92.4% | 99.4% | 0.9782 | **10 / 10 PASS** |

`d4h4 + k5_core3` 分領域細節（vs 原生 Full-k8）：
- **`code`**：PPL `1.27 → 1.24`（Top-1 一致率 **`97.9%`**）
- **`math`**：PPL `1.31 → 1.47`（Top-1 一致率 **`95.5%`**）
- **`json`**：PPL `3.95 → 3.93`（Top-1 一致率 **`88.5%`**）
- **`zh_tw`**：PPL `4.87 → 5.46`（Top-1 **`85.2%`**，Top-5 高達 **`99.3%`**）

### 3. 微算子延遲與消融數據（Apple M5）

| 算子模組 | 優化前 | 優化後 | 加速幅度／結論 |
|---|---:|---:|---|
| `DFlash 2 selector`（vocab projection + argmax/path） | `4.76 ms` | **`0.73 ms`** | **`6.5×`**（`vocab_top16_fused` + `candidate_select_path_fused`） |
| `DFlash 2 trunk`（kv_proj + gate_up + compiled conv） | `5.89 ms` | **`3.79 ms`** | **`1.55×`** |
| `Draft propose (L=8)` 端到端 | `13.01 ms` | **`5.73–5.84 ms`** | **`2.23–2.27×`**（共享 4-bit head 勝過獨立 3-bit 的 `8.22 ms`） |
| `Target verify (L=8, k5_core3)` | ~`101 ms` (k8) | 最低 **`59.03 ms`** | 透過 `k5_core3` + block MSL 融合核實現 |

### 4. Phase 3A / 3B 帕累托校準摘要（擷取關鍵候選）
完整歷史紀錄留存於 Git 歷史（以下擷取核心結論表）：

| 候選配置 | 10 項準確度 | 失敗題號 | 短序列平均速度 | 備註 |
|---|---:|---|---:|---|
| **`k5_core3`**（推薦預設） | **10 / 10** | — | **`62.66` / `58.17 tok/s`** | **唯一同時兼顧滿分與最高平均速度** |
| `k4_core3` | **10 / 10** | — | `56.02 tok/s` | 外層降至 4 專家，`math` τ 下降導致較慢 |
| `k5_core3_p3k4` | **10 / 10** | — | `52.59 tok/s` | Pass 3 降至 4 專家雖仍滿分但降低部分 τ |
| `k5` / `k4`（均勻裁剪） | `9 / 10` | `#6 python_bsearch` | `48.13` / `57.28 tok/s` | 均勻裁剪反而在 `#6` 二分搜尋失分 |
| `k5_core4_p3k4_topp85` | `9 / 10` | `#6 python_bsearch` | `50.20 tok/s` | `top_p=0.85` 仍損及精確演算法邊界 |
| `k5_core3_topp88` | `8 / 10` | `#2 math_prob`, `#6` | `57.78 tok/s` | 過度省略尾部專家造成數學與程式碼退化 |
| `k4_core3_moeskip0_p3k2` | `8 / 10` | `#6`, `#7` | `62.26 tok/s` | 削弱 Pass 3 傷及程式碼嚴格測試 |
| `k5_core2_p3k4` / `k5_core2_p3k3` | `6 / 10` | `#4,#6,#7,#8` 等 | `56.94` / `54.02 tok/s` | 核心 Pass 1–2 裁至 2 專家導致嚴重失憶 |
| `k5_core3_moeskip70_p3k0` / `k4_passexit2` | `2 / 10` / `1 / 10` | 大多數題目 | `47.88` / `57.75 tok/s` | 證明 **Pass 3 絕對不可跳過** |

---

## 六、實測證偽／放棄方案與物理牆結論

本專案同樣完整保留失敗與證偽紀錄，避免後人重踩相同的坑：

1. **MoE 3-bit → 2-bit 二次量化（`gs=32`）**：不僅造成品質明顯劣化（甚至觸發幻覺拒答），在 Apple M5 上因 unpack 開銷反而比 3-bit **更慢**（`110 ms` vs `101 ms`），立即淘汰。
2. **盲目拉長草稿區塊至 `block_size = 12 / 16`**：超出 `incoai/Inkling-2-Mini-DFlash2` 原始訓練區塊長度分佈，接受長度 `τ` 不增反降且單次驗證時間拉長。
3. **Adaptive VarLoop 直接跳過或歸零 Pass 3（`pass_exit` / `p3k0`）**：雖提供可配置開關，但在自動化測試中精準度崩跌至 **`1/10–2/10`**，實證表明 `inkling2_loop` 非常依賴第 3 輪核心循環完成多步邏輯收斂。
4. **獨立 3-bit Draft `lm_head`**：相比與目標模型共享的 4-bit `lm_head`，獨立 3-bit 版本在 M5 NAX 硬體單元上反而變慢（`8.22 ms` vs `5.84 ms`）。
5. **手寫純量位元組 `coalesced_qmv_3bit`**：實測效能（`JSON 45.08 tok/s`）不如直接呼叫 MLX 原生 Metal 4 NAX 矩陣核 `gather_qmm(..., sorted_indices=True)`（`JSON 64.79 tok/s`），因此最終驗證期採用原生 NAX 路徑。
6. **小規模本地 LoRA 繁中蒸餾（60 筆訓練軌跡、rank 16）**：在修復 Teacher/Student softcap 對齊（`cap=30`）後雖降低 `val_loss`（`4.3516 → 3.7891`）並拉升 `code` 接受長度（`τ: 4.13 → 4.54`），但在繁體中文上未超越上游權重（`τ: 1.90` vs `2.31`），經品質閘門篩選後保留上游 `incoai/Inkling-2-Mini-DFlash2` 為預設草稿器。

### 誠實的物理結論：距離「全場景 90+ tok/s」還差哪最後一哩路？
在 Apple M5 `153 GB/s` 的物理牆下：
- 目前我們已在低/中熵與長文結構化場景全面超車或突破極限：**JSON `122.15 tok/s`、Math `74.03–74.52 tok/s`、Code `69.65 tok/s`、9.6K Decode `54.19 tok/s`（較 Strata `+85%`）、9.6K Prefill `922.3 p/s`（較 Strata `+93%`）、繁中日常 `39.89–41.40 tok/s`（較 Strata `+22–26%`）**，且記憶體壓在 `11.9–13.7 GiB`、`10/10` 全過。
- 繁體中文（`t=1.0`）單靠純算子與運行期技巧已碰觸邊際極限——瓶頸主因在於 **DFlash 2 繁中 `τ` 僅約 `1.67–2.31`**（高隨機採樣下區塊擴散猜中率不足以攤平 K=8 驗證成本，因而觸發 1-token fallback 退回單 token `~41 tok/s` 物理牆）。
- 若要讓**繁體中文、寫碼、數學與長文全數穩站 `90+ tok/s`**，下一步必須走「訓練級」突破：
  1. 使用大規模（10,000–50,000 筆繁中＋程式碼軌跡）重新蒸餾/預訓練 `DFlash 2`，把繁中接受長度從 `2.0` 推升至 **`≥ 5.0`**；
  2. 針對目標模型進行離線 **Hessian-aware / AWQ 混合位寬 PTQ 重壓縮**（在保留外層與關鍵權重精度的同時將 MoE 平均位寬進一步壓低）。

---

## 七、快速開始與 CLI 使用指南

> [!IMPORTANT]
> 本 Repository **不包含** 模型大檔（`.safetensors`、`models/`、`data/`）。首次執行時會自動透過 `huggingface_hub` 下載目標模型 `VisualInference/Inkling-2-Mini-MLX-3bit` 與草稿模型 `incoai/Inkling-2-Mini-DFlash2`。

### 1. 環境建置（Apple Silicon macOS + `uv`）

```bash
git clone https://github.com/ckijficqstrvy/inkling-turbo.git
cd inkling-turbo
uv venv --python 3.12
uv pip install -e .
```

### 2. 環境設定檔（`.env`）

所有模型路徑、HuggingFace Repo、快取與結果目錄，以及推論預設參數皆集中由 [`src/inkling_turbo/env.py`](src/inkling_turbo/env.py) 與範本 [`.env.example`](.env.example) 管理：

```bash
cp .env.example .env
# 依需求修改 .env（例如自訂 INKLING_MODELS_DIR 或取消註解 Phase 4 最佳預設）
```

- **參數優先序**：`CLI 參數` > `Shell 環境變數 (INKLING_*)` > `.env` 設定檔 > 內建預設值
- 若有多組環境配置，亦可透過頂層旗標指定設定檔：`.venv/bin/inkling-turbo --env-file /path/to/custom.env bench`

### 3. 硬體檢查與 CLI 執行

```bash
# 查看 M5 Metal 裝置資訊與當前解析後的環境設定
.venv/bin/inkling-turbo info

# 單次對話生成（推薦 Phase 4 最佳實測配置）
.venv/bin/inkling-turbo chat \
  --prompt "請用繁體中文條列說明 Apple Silicon 統一記憶體架構對 LLM 推論頻寬的優勢。" \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 5 --moe-core-k 3 \
  --temp 1.0 --max-tokens 256

# 執行 5 大場景端到端測速（繁中 / 寫碼 / 數學 / JSON / 9.6K 長文）
.venv/bin/inkling-turbo bench \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 5 --moe-core-k 3

# 執行 10 項自動化準確度回歸評測
.venv/bin/inkling-turbo eval \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 5 --moe-core-k 3
```

---

## 八、原生 Swift macOS 控制台與多協定 Agent / Magpie 閘道

為取代瀏覽器 WebView 佔用，本專案內建輕量化原生 SwiftUI macOS 應用程式 [**`Inkling Turbo 控制台.app`**](app/InklingTurboConsole/)（Apple Silicon 發行版約 `2.0 MB`），搭配零 MLX 相依的背景守護程式（`inkling-turbo daemon`）與獨立 MLX 引擎行程（`inkling-turbo engine`）：

### 1. 編譯與啟動控制台 App

```bash
./scripts/build_macos_app.sh
open "Inkling Turbo 控制台.app"
```

或使用無頭背景伺服器模式（自動開啟閘道＋預載模型）：

```bash
.venv/bin/inkling-turbo serve --control-port 18088
```

### 2. 核心功能與極低資源設計
- **完全隔離推論記憶體**：Swift 控制台與 `daemon`（`127.0.0.1:18088`）皆不載入 MLX / Metal，按「停止引擎」即完整結束 `engine` 子行程並 100% 歸還統一記憶體；視窗最小化／隱藏即自動暫停輪詢。
- **三選一安全關閉對話框**：按關閉可選擇「取消」、「僅關閉控制台（保留背景服務與 MenuBar 狀態列）」或「停止引擎與閘道並關閉」。
- **掛載參數與一鍵預設**：支援 `8K / 16K / 32K / 64K / 128K` 上下文長度調整（附即時 Metal 記憶體預估）、Base / DFlash 2 模型切換、`dense_bits` / `head_bits` / `chunk_size` / `block_size` / `adaptive_draft` / `moe_top_k` / `fuse` / `caffeinate` 防休眠調校。
- **對外多協定閘道（預設 `:11435`）**：支援 **OpenAI / Magpie**（`/v1/models` 含完整 `supported_reasoning_levels`、`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/props`）、**Ollama**（`/api/tags`、`/api/ps`、`/api/show`、`/api/chat`、`/api/generate`）與 **Anthropic**（`/v1/messages`、`/v1/messages/count_tokens`），可選 `127.0.0.1`、Tailscale IP 或 `0.0.0.0`、API Key 保護、JIT 自動喚醒、閒置自動卸載與 7 級全域思考政策。
- **前綴快取（Prefix KV，預設開啟）**：續聊與共用同一組系統提示的新對話會直接沿用已算好的狀態。以 `--prefix-cache / --no-prefix-cache`、`--prefix-cache-max-gib`（預設 `2.0`）或 `INKLING_PREFIX_CACHE`、`INKLING_PREFIX_CACHE_MAX_GIB` 調整；在預設 2 GiB 下，約 6 萬 tokens 以上的單一前綴會超過上限而不快取。
- **完整可觀測性（不含測試頁籤）**：即時顯示引擎相位（`idle / prefill / decode`）、Metal 4 Active/Peak/Cache 記憶體、系統 `vm_stat`、Decode `tok/s` 與 Metal 趨勢圖、Prometheus `/metrics`、最近 100 筆請求追蹤與即時日誌過濾。

---

## 九、Phase 6–10 → Stage 1/2 → Route 3A：256K 高併發、Draft v4 與混合 2/3-bit 突破

在完成 Phase 0–5 單機底座與 DFlash 2 v2 蒸餾（Colab 無偏全詞表蒸餾，繁中 `t=1.0` `45.37 tok/s`、數學 `84.72 tok/s`、`10/10 PASS`）後，系統進一步演進為完整的企業級 256K 多人服務平台與混合 2/3-bit 推論引擎：

### 1. Phase 6–10：256K 長上下文與高併發多人服務引擎（`d5ff7a8` → `58d0cec`）
- **Hybrid Paged KV Pool（[`src/inkling_turbo/paged_cache.py`](src/inkling_turbo/paged_cache.py)）**：
  - 8 層 Global 訪問採用 **64-token 分頁式 FWHT-128 `k8v4` 量化＋Quest 分頁邊界稀疏注意力（`sparse_budget=4096`）**，實測每頁精確佔用 `0.796875 MiB`（`12.75 KiB/tok`），**每位 256K 用戶僅需 `3.1875 GiB` Global KV ＋ `0.16 GiB` SWA/Conv = `3.35 GiB`**，且實測 5.8K → 22.9K 解碼速度維持 **`O(1)` 不掉速（`23.6 → 24.0 tok/s`）**。
  - **64-token Radix Prefix Tree（0-Copy）**：跨多使用者／多輪對話共用系統提示與專案文件頁（引用計數＋安全 LRU 驅逐＋`BoundarySnapshot`/`TerminalSnapshot` 精準還原 SWA 與 48×4 ShortConv 狀態），支援選擇性非同步 SSD L2 Offload。
- **Continuous Batching + Chunked Prefill + NAX 分頁注意力（[`src/inkling_turbo/scheduler.py`](src/inkling_turbo/scheduler.py)）**：
  - 單一 GPU 排程執行緒支援 **`solo_turbo`（單人極速＋Draft v4）** 與 **`multi_user`（多人連續批次＋Paged KV）** 主開關切換（整合至原生 SwiftUI 控制台 App）。
  - 實作 `paged_k8v4_dequantize` 接入 Metal 4 NAX `band_attention_nax`（48 邏輯層 `0.0` 位元等價），將 4-Agent `mixed_hol` 短請求 TTFT 壓低 **46.6×**（`29,061 → 623 ms`），雙層斷線偵測（`AsyncGateway` + `MSG_PEEK`）確保取消請求 `0` 殭屍槽位。
  - 內建硬體自動偵測（[`src/inkling_turbo/hardware_profile.py`](src/inkling_turbo/hardware_profile.py)），自動依 24 GB → 64 GB → 96 GB → 128 GB → 256 GB 統一記憶體動態配置 KV 池、批次上限與前綴快取預算。

### 2. Stage 1 & Stage 2：64K 混合實證雙語短表 ＋ Draft v4（4-bit QAT）（`18ef9bf`、`milestone-20261226-draft-v4`）
- **Stage 1 零損加速（[`src/inkling_turbo/shortlist.py`](src/inkling_turbo/shortlist.py)）**：建構 **65,536 混合實證雙語草稿短表**（驗證端嚴格保持完整 200,058 詞表，0.00% 精度損耗）與 `M=1..16` 泛化驗證核。
- **Stage 2 Draft v4（[`colab/dflash2_zhtw_finetune.py`](colab/dflash2_zhtw_finetune.py)）**：於 Colab L4（1,600 steps，納入 100 筆本機 M5 實跑 on-policy 軌跡）修復 Target-Matched 特徵抽取、FP32 Master Weights + 4-bit `gs=64` STE QAT、Student-Top8 ∪ Teacher-Top16 + Scheduled Sampling、密集 4-Anchor 取樣與 EMA 抗遺忘正則；在同機 8 場景溫控 A/B 較 v3 全面提速 **`+6.63%`**（30 題均速 `56.76 → 62.59 tok/s`，`+10.27%`）。

### 3. Route 3A：48 層循環感知雙語 GPTQ+AWQ 混合 2/3-bit（`mix18`）＋ 零尾數 `VPT=8` 2-bit Metal 核（`09e3f6c`、`milestone-20261226-route3a`）
- **雙語循環感知 GPTQ+AWQ 量化（[`colab/quantize_route3a_gptq.py`](colab/quantize_route3a_gptq.py)、[`scripts/assemble_route3a_mlx.py`](scripts/assemble_route3a_mlx.py)）**：
  - 於 256 筆去污染雙語資料收集全 24 層精準 `w13` Hessian（核心層自動疊加 3 輪循環訪問）與 3,072 顆專家獨立 `down_proj` Hessian，透過 9 階 BF16-scale 最佳裁切＋批次 Cholesky GPTQ，將 2-bit 驗證 KL 誤差較 RTN 砍半（`0.3936 → 0.2028`）。
  - 發現循環核心尾段 6 層（`layers [10, 13, 14, 15, 16, 17]`）跨輪誤差放大最顯著，組裝出 **`mix18`（18 層 2-bit + 6 核心層 3-bit，總權重 `8.94 GiB`，比舊 3-bit 省下 `2.14 GiB`）**。
- **零尾數 `uint16_t` `VPT=8` 2-bit Metal 專核（[`src/inkling_turbo/kernels/moe_verify.py`](src/inkling_turbo/kernels/moe_verify.py)）**：
  - 消除舊版 `VPT=16` 在 `K=2304/1152` 尾段的 50–75% SIMD 空轉，將 `gate_up` 提速 **1.37×**、`down_proj` 提速 **1.66×**（單次 48 層驗證省 `33 ms`），並統一 `M=1` 與 `M=8` 路徑達成位元一致。

### 4. Route A 自動難度思考路由、自檢修復與單調 Sticky KV 快取（`5c8afd9`）
- **零 MLX 難度路由器（[`src/inkling_turbo/effort_router.py`](src/inkling_turbo/effort_router.py)）**：
  - 將 `dialect.py` 中 `"auto"` / `"adaptive"` / Anthropic `thinking: {"type": "adaptive"}` 正確映至自動路由（不再直接映成 `"high"`），依題型訊號（程式碼／簽名、數學邏輯、排列組合、推理排行、多項限制、長文檢索與明確快答／深思指令）分派 `none` / `low` / `medium` / `high`。
  - **兩大引擎護欄**：工具／Agent 模式強制保底 `low`（避開 `effort=none + tools` 退化陷阱）；工具連敗 2 次或觸發 `StallWatchdog` 時單調升級（`low → medium → high`）。
- **單調 Sticky Prefix KV 快取保護**：
  - 由於 `chat_template.jinja` 將 `Thinking effort level: X` 置於第一個非 `system` 訊息之前，對話中途降檔會讓整段 Prefix KV Cache 失效。
  - **控制台 Agent**：[`runtime.py`](src/inkling_turbo/agent/runtime.py) 維護會話級 `_session_auto_effort`，並於重啟或 `fork_session` 後從歷史 JSONL 的 `routed_effort` 自動回填，只升不降。
  - **外部多協定閘道**：[`gateway.py`](src/inkling_turbo/gateway.py) 與 [`async_gateway.py`](src/inkling_turbo/async_gateway.py) 共用 `StickyEffortCache(max_entries=512)`（僅對含至少一則 `assistant` 回覆的完整前序對話 SHA-256 建立索引，不留原始對話、新對話 Turn 1 零碰撞）。
- **自檢修復與 UI 可觀測性**：
  - 在 `runtime.py` 5 處內部 `reasoning_effort="none"` 呼叫（`run_self_test`、L2 審查、`delegate_subagent`、歷史壓縮、`repetition_loop` 熔斷恢復）補上 `exact_effort=True`（送出 `X-Inkling-Exact-Effort: 1`），並讓自檢空輸出時回報 `finish_reason` 與 `thinking_chars`。
  - SwiftUI 控制台（[`GatewayView.swift`](app/InklingTurboConsole/Sources/InklingTurboConsole/Views/GatewayView.swift)、[`AgentTestView.swift`](app/InklingTurboConsole/Sources/InklingTurboConsole/Views/AgentTestView.swift)）新增 `auto（自動路由）` 選項，並於每則助理回覆正下方渲染彩色膠囊標籤（含升級軌跡與判斷原因，重開歷史對話亦保留）。
- **本機預設與實測**：
  - 現役本機預設切至 **`mix18 + k6_core4 + default_reasoning_effort=auto + force_reasoning_effort=false`**（40 題合計與 `k6_core5` 同為 `37/40` 平手，每輪 `77.5 → 71.4 ms`；6 題日常短對話 `auto=none` 共 `10.39s / 403t` vs 固定 `low` `16.95s / 877t`，快 **`1.63×`**、省 **54% tokens**）。
  - *限制備註*：往上升級當輪仍會重算一次 Prefill（訓練模板限制）；且本版為純規則啟發式路由，回覆下方標籤方便觀察是否有語意錯配，累積回饋後再決定是否升級為訓練型 router。

---

## 十、多人併發甜蜜點實測、三方對照與未來硬體配比

### 1. 三方同機同題橫向對照（Apple M5 24 GB，詳見 [`docs/COMPARISON_3WAY_20261226.md`](docs/COMPARISON_3WAY_20261226.md)）

| 實測指標（Apple M5 24 GB） | 舊 `3-bit` + `k5_core3` + Draft v4 | **Route 3A `mix18` + `k6_core4`（現役預設）** | **Route 3A `mix18` + `k6_core5`（10/10 備選）** | 獨立對照 `Neutrino-2` + `Draft v4` |
|---|---:|---:|---:|---:|
| 主模型權重體積 | `11.08 GiB` | **`8.94 GiB`** | **`8.94 GiB`** | `4.84 GB`（RSS `5.26 GiB`） |
| 10 題標準回歸 | `10 / 10` | `9 / 10` | **`10 / 10`** | `10 / 10` |
| **30 題進階鑑別精度** | `24 / 30` (80.0%) | **`28 / 30` (93.3% 平手最高)** | `27 / 30` (90.0%) | `28 / 30` (93.3%) |
| ├ 繁中嚴格指令 (`Z01–Z04`) | `2 / 4`（滲簡體） | **`4 / 4`（0 簡體）** | **`4 / 4`（0 簡體）** | `4 / 4` |
| **30 題平均解碼速度** | `62.59 tok/s` | **`59.99 tok/s`（`+9.6%` vs N2）** | `53.17 tok/s` | `54.74 tok/s` |
| **Non-Thinking 4 場景平均** | `58.00 tok/s` | **`56.19 tok/s`（`+16.6%` vs N2）** | `55.32 tok/s` (`+14.8%`) | `48.18 tok/s` |
| **長文 Prefill（2K–23K）** | `~700–1,000 tok/s` | **`662–707+ tok/s`（~2× 快！）** | **`662–707+ tok/s`（~2× 快！）** | `356–429 tok/s` |
| 最大上下文 / 多人引擎 / 授權 | **256K / 15+ 人 / Apache-2.0** | **256K / 15+ 人 / Apache-2.0** | **256K / 15+ 人 / Apache-2.0** | 131K / 單機 / Fermion 1.1 |

> **為何不進一步投入 Route 3B（Trellis/QTIP）**：以上對照已實證非 NAX 查表核在長上下文 Prefill 會慢近 2 倍，且在 128–256 GB 多人架構下省下的 ~3 GB RAM 微不足道；維持原生 MLX `mix18` 是最平衡的量產底座。

### 2. 多人併發甜蜜點實測與未來硬體配比（詳見 [`docs/MULTI_USER_SIZING_20261226.md`](docs/MULTI_USER_SIZING_20261226.md)）

於 Apple M5 24 GB 實測 `B=1..8` 突發與 `N=4..20` 交錯負載（`100%` 通過、Peak `≤ 13.34 GiB`），並結合單 GPU 閉環模擬校準未來機型（目標：一般辦公錯開提問、95% 首字等待 `TTFT p95 ≤ 2.0s`、每人輸出 `≥ 40 tok/s @ 256K`）：

| 硬體規格 | 建議 `max_batch` | **一般辦公錯開（全 256K）甜蜜點** | **一般辦公錯開（中短文）甜蜜點** | **15 人錯開全 256K 實測／推演體感** |
|---|---:|---:|---:|---|
| **現有 M5 24 GB**（實測 `153 GB/s`） | `4`（`k6_core4`） | **6 人**（宜 ≤32K，`13 tok/s`） | **6–8 人**（`15–19 tok/s`，TTFT `0.5s`） | 排隊過久（`TTFT 10–30s`），僅供驗證與 6–8 人使用 |
| **M5 Max 128 GB**（`546–614 GB/s`） | `4` | **12–13 人**（`42–49 tok/s`） | **15–16 人**（`48–57 tok/s`） | `36–43 tok/s`，`p50=0.15s / p95=3.0–3.8s`（堪用上緣） |
| **M5 Ultra 96 GB**（`819+ GB/s`） | `6` | **14–16 人**（RAM 封頂 17 人） | **15–17 人** | `62+ tok/s`，但 96 GB 幾乎塞滿、缺 Radix 快取空間 |
| **M5 Ultra 256 GB**（`819–1,092 GB/s`） | `6` | **23–31 人**（`44–57 tok/s`） | **28–39 人**（`53–64 tok/s`） | **`62–92 tok/s`，`TTFT p95 ≤ 0.16s`，還剩 `125 GiB` 存快取！** |

---

## 十一、專案結構、文件索引與自動化測試

### 1. 技術論文與里程碑文件索引

| 文件 | 內容摘要 |
|---|---|
| [`docs/PAPER_INKLING_TURBO_2026.md`](docs/PAPER_INKLING_TURBO_2026.md) | **完整技術論文**：架構推導、Metal 4 算子、256K 分頁 KV、Draft v4、Route 3A、三方實測與閉環硬體配比 |
| [`docs/PROGRESS_LEDGER.md`](docs/PROGRESS_LEDGER.md) | **專案進度與里程碑總帳**：全期進度表、Git 標籤、雲端成本帳本、決策紀錄與後續路線圖 |
| [`docs/MILESTONE_20261226.md`](docs/MILESTONE_20261226.md) | 里程碑 1：高併發多人引擎＋Stage 2 Draft v4（4-bit QAT）＋64K 雙語短表 |
| [`docs/MILESTONE_20261226_ROUTE3A.md`](docs/MILESTONE_20261226_ROUTE3A.md) | 里程碑 2：方案 3A `mix18` 混合 2/3-bit GPTQ+AWQ ＋ 零尾數 `VPT=8` 2-bit Metal 核 |
| [`docs/COMPARISON_3WAY_20261226.md`](docs/COMPARISON_3WAY_20261226.md) | 三方同機橫向對照（舊 3-bit vs Route 3A `mix18` vs `FermionResearch/Neutrino-2`） |
| [`docs/MULTI_USER_SIZING_20261226.md`](docs/MULTI_USER_SIZING_20261226.md) | 多人併發掃描（`B=1..8`、`N=4..20`）、一般使用者甜蜜點實測與 M5 Max/Ultra 採購指南 |

### 2. 專案目錄結構

```text
inkling-turbo/
├── .env.example                # 環境變數、目錄路徑與推論預設範本
├── app/InklingTurboConsole/    # 原生 SwiftUI macOS 14+ 控制台 App（含單人極速／多人共用主開關）
├── docs/                       # 完整技術論文、專案進度總帳、里程碑、三方對照與硬體配比報告
├── src/inkling_turbo/
│   ├── cli.py                  # CLI 入口 (info / chat / bench / eval / engine / daemon / serve)
│   ├── config.py               # Inkling-2-Mini (inkling2_loop) 與 RuntimeConfig 規格
│   ├── hardware_profile.py     # Apple Silicon 統一記憶體自動偵測與動態 KV/批次預算配置
│   ├── paged_cache.py          # HybridPagedKVPool (FWHT-128 k8v4 + Quest 4K) + 64-tok Radix Prefix Tree + SSD Offload
│   ├── scheduler.py            # 單 GPU 連續批次排程器（solo_turbo + multi_user + Chunked Prefill）
│   ├── async_gateway.py        # 高併發非同步四協定閘道（OpenAI/Anthropic/Ollama/Magpie）與斷線零殭屍取消
│   ├── tenant.py               # 多租戶公平配額與速率管理
│   ├── shortlist.py            # 64K 混合實證雙語草稿短表產生與載入器
│   ├── dialect.py              # Inkling channel/tool 解析器、7 級思考與 auto 正規化、SSRF 防護
│   ├── effort_router.py        # 零 MLX 自動難度思考路由（Route A）與 SHA-256 LRU StickyEffortCache
│   ├── engine_server.py        # 獨立 MLX/Metal 推論引擎行程與 /health /metrics 端點
│   ├── gateway.py              # 零 MLX 閘道控制面、JIT 喚醒與控制守護程式
│   ├── env.py                  # 集中式 .env 解析與預設參數載入模組
│   ├── loader.py               # 選擇性載入、混合位寬載入與執行期 d4h4 混合量化
│   ├── model.py                # 48-visit Looped Transformer、paged forward、MoE 排序與融合調度
│   ├── cache.py                # SinkRingKVCache / SinkKVCache / ConvStateCache O(1) 回滾
│   ├── prefix_cache.py         # 單人前綴 KV 快取管理
│   ├── generate.py             # 1-token 自回歸引擎（含 Chunked Prefill）
│   ├── dflash2.py              # DFlash 2 區塊擴散草稿模型（4-bit QAT、短表映射與 Metal 選擇器）
│   ├── speculative.py          # Speculative 解碼、Compact Top-256 拒絕採樣、Prompt Lookup 與 Roofline 回退
│   └── kernels/
│       ├── attention.py        # swa_sconv_attn_prep_{1tok,block}, ring/full 1-pass & NAX Flash
│       ├── paged_kv.py         # 原地 Metal 4 分頁 KV 寫入、FWHT-128 k8v4 反量化與 Quest 稀疏核
│       ├── conv.py             # short_conv (4-tap), dynamic_conv
│       ├── depth.py            # depth_mix, attention_residual, message_gates
│       ├── moe.py              # route_decode, softcapped_swiglu_fused, combine_routes_sconv_*
│       ├── moe_nax.py          # M5 NAX segmented sorted gather, row_map, Softcapped SwiGLU epilogue (Apache-2.0)
│       ├── moe_verify.py       # Verify-block L2 聚合核 ＋ 零尾數 uint16_t VPT=8 2-bit Metal 專核 (Apache-2.0)
│       └── draft.py            # vocab_top16_fused, candidate_select_path_fused
├── benchmarks/
│   ├── speed_bench.py          # 5 場景測速腳本
│   ├── accuracy_eval.py        # 10 項自動化評測
│   ├── accuracy_eval_extended.py   # 30 題進階鑑別評測（Math/Coding/Logic/JSON/LongCtx/zh-TW）
│   ├── bench_dflash2_v4_ab.py  # 8 場景溫控交錯 Draft A/B 評測
│   ├── multi_agent_loadtest.py # 跨平台（macOS/Windows）多代理高併發壓測與隔離驗證
│   ├── bench_concurrency_sweep.py  # 多人突發、Agent 交錯與 23K 長文 KV/Prefill 掃描
│   ├── bench_sweet_spot.py     # B=1..6 逐槽拐點與一般使用者錯開甜蜜點量測（新機開箱必跑）
│   └── results/                # 完整 JSON / Markdown 實測數據歸檔
├── colab/
│   ├── dflash2_pt.py           # PyTorch / CUDA DFlash 2（含 4-bit STE QAT、FP32 master、BF16 匯出）
│   ├── inkling2_teacher_pt.py  # 48-visit Inkling-2-Mini PyTorch Teacher（NVFP4 / MXFP8 反量化）
│   ├── dflash2_zhtw_finetune.py    # Stage 2 Draft v4 三階段 Colab 斷點續訓腳本
│   ├── quantize_route3a_gptq.py    # Route 3A 48 層循環感知雙語 GPTQ+AWQ 量化器
│   └── dflash2_zhtw_finetune.ipynb # Colab L4 / A100 / G4 開箱即用 Notebook
├── scripts/
│   ├── assemble_route3a_mlx.py     # 本機組裝 all2bit / mix18 混合位寬 MLX 權重
│   ├── generate_local_onpolicy_m5.py # 本機 M5 deployed 模型 on-policy 軌跡採樣
│   ├── build_macos_app.sh      # 編譯 Swift 控制台並封裝簽署 Inkling Turbo 控制台.app
│   ├── distill_dflash2.py      # 本機 MLX DFlash 2 LoRA 自蒸餾管線
│   └── prepare_dflash2_dataset.py  # 繁中 / Code / Math / JSON 語料清理與去污管線
└── tests/                      # 24 組單元與整合測試（涵蓋位元等價、分頁 KV、高併發、自動路由與閘道）
```

### 3. 執行完整測試套件

最近一次完整實機測試（Apple M5 24 GB · MLX 0.32.5 · Route 3A `mix18` + Route A `effort_router`）：**`136 passed, 2 skipped, 0 failed`**（2 項 skipped 為本機精簡 `.venv` 未安裝 PyTorch 時自動跳過的 PyTorch 對照測試）：

```bash
.venv/bin/pytest tests/ -q
```
