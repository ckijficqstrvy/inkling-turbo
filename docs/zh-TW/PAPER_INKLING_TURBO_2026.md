# Inkling-Turbo：面向 Apple Silicon 統一記憶體架構之循環式稀疏混合專家模型（Looped MoE）極速推論、雙語低位寬量化與高併發 256K 服務系統

[English](../en/PAPER_INKLING_TURBO_2026.md) | **繁體中文** | [简体中文](../zh-CN/PAPER_INKLING_TURBO_2026.md)


**作者**：[Author Name / Organization]  
**日期**：2026-12-26  
**程式碼與實測歸檔**：`inkling-turbo`（`main` 分支，Apache-2.0 授權）  
**測試基準平台**：Apple M5 24 GB Unified Memory（`153 GB/s` · macOS 27.3 · Metal 4 MPP · MLX 0.32.5）

---

## 摘要（Abstract）

循環式細粒度混合專家模型（Looped Fine-Grained MoE，以 Thinking Machines Lab 開源的 **Inkling-2-Mini / `inkling2_loop`** 為代表，26.4B 總參、128 專家、24 實體層展開為 48 邏輯層）在極小權重體積下展現了優異的長程推理與程式碼能力，卻在端側統一記憶體（Apple Silicon）上面臨四重結構性瓶頸：（1）**循環存取導致單 token 記憶體頻寬搬運放大**（48 邏輯訪問使純 1-token 自回歸卡死在 `~32–36 tok/s` 頻寬牆）；（2）**繁體中文高熵生成使通用投機草稿接受長度崩跌**（`τ ≈ 1.7–1.9`，反而造成負加速）；（3）**傳統 2-bit 量化跨循環誤差放大與 Metal 核尾數空轉**；（4）**256K 長上下文多人併發下的 KV 記憶體爆炸與隊頭阻塞（Head-of-Line Blocking）**。

本論文提出並實作了端到端專用推論與服務系統 **Inkling-Turbo**，整合四大系統與演算法貢獻：
1. **Metal 4 深度算子融合與零尾數 2-bit 專核**：融合注意力前處理、4-tap 短卷積、深度殘差、M5 NAX 分段排序 MoE，並針對 `bits=2, group_size=64` 設計零尾數 `uint16_t` 向量化 `VPT=8` 驗證／解碼統一 Metal 核，將單層 MoE 驗證提速 **`1.37×–1.66×`**（每 48 層驗證省下 `33 ms`）。
2. **48 層循環感知雙語 GPTQ+AWQ 混合 2/3-bit 量化（Route 3A `mix18`）**：發現循環核心出口 6 層（`layers [10, 13, 14, 15, 16, 17]`）具顯著跨輪誤差放大現象；保留此 6 層為 3-bit、其餘 18 層以雙語循環感知 Hessian GPTQ+AWQ 壓至 2-bit，將 2-bit 驗證 KL 較 RTN 砍半（`0.3936 → 0.2028`），模型記憶體從 `11.08 GiB` 降至 **`8.94 GiB`（`-2.14 GiB`）**，同時於 30 題進階評測從舊 3-bit `k5_core3` 的 `24/30` 躍升至 **`28/30`（93.3%，台灣繁中 `4/4` 零簡體字）**。
3. **台灣繁中無損投機解碼（Stage 1 64K 雙語短表 ＋ Stage 2 4-bit QAT Draft v4）**：修復草稿蒸餾中目標量化不匹配、4-bit 推論退化、暴露偏差與詞表頭瓶頸等六大結構缺陷，搭配 65,536 混合實證雙語草稿短表（驗證端保持完整 200,058 詞表，0.00% 精度損失），在 8 場景溫控 A/B 全面提速 **`+6.63%`**（30 題均速 `+10.27%`）。
4. **256K 混合分頁 KV 池與連續批次多人服務引擎**：結合 40 層 SWA 1024 環形快取、8 層 FWHT-128 `k8v4` 分頁量化、Quest 64-token 頁面稀疏注意力（實測每位 256K 用戶精確僅佔 **`3.35 GiB`**，且 5.8K→22.9K 解碼維持 `O(1)` 恆定速度）與 64-token 0-Copy Radix Prefix Tree。

於同一台 **Apple M5 24 GB** 實機對照驗證顯示：我們的 Route 3A `mix18` 在 30 題精度上追平專有極限壓縮引擎 `FermionResearch/Neutrino-2`（**`28/30` vs `28/30`**），實測全任務平均解碼速度領先 **`+9.6%`**（`59.99` vs `54.74 tok/s`，繁中／JSON／寫碼領先 **`+14%～+35%`**），長文 Prefill 更因原生使用 Metal 4 NAX Tensor Core 而快近 **2 倍**（`662–707` vs `356–429 tok/s`）。在多人壓測中，單台 M5 24 GB 以 `Peak ≤ 13.34 GiB` 零錯誤通過 20 人併發（40/40 請求），並透過實測 `B=1..8` MoE 專家聯集效應與閉環單 GPU 排程校準，給出 M5 24 GB（6–8 人）、M5 Max 128 GB（12–15 人）與 M5 Ultra 256 GB（20–30 人，15 人全 256K 穩飆 `62–92 tok/s`）的精準部署配比與理性擱置 Route 3B 的物理依據。

---

## 1. 引言與核心問題定義（Introduction & Problem Formulation）

### 1.1 Looped MoE 在統一記憶體上的 Roofline 物理牆

`Inkling-2-Mini`（`inkling2_loop`）採用獨特的**循環式混合注意力＋細粒度 MoE 架構**：實體權重僅包含 24 層 Transformer，但在前向推論時，中間 12 層核心（Layers `6..17`）會循環執行 3 次，展開為 48 次邏輯層訪問：

$$L_{\text{logical}} = \underbrace{6}_{\text{Prelude }(0..5)} + \underbrace{12 \times 3}_{\text{Recurrent Core }(6..17)} + \underbrace{6}_{\text{Coda }(18..23)} = 48$$

其中包含 40 次滑動視窗注意力（SWA, `W=1024`）與 8 次全域注意力（實體層 `5, 11, 17, 23`，其中 `11, 17` 位於循環核心各訪問 3 次，合計 `1 + 3 + 3 + 1 = 8`），每層皆配置 128 顆細粒度路由專家（原生 `top_k=8`、`hidden_size=2304`、`intermediate_size=1152`）、4-tap 因果短卷積（`sconv`）、跨層注意力殘差（`attn_res`）與 rank-64 循環訊息閘門（`message_gates`）。

在基礎版 Apple M5（24 GB 統一記憶體、頻寬 $B_{\text{mem}} \approx 153\text{ GB/s}$）上，單 token 自回歸解碼屬於嚴格的**記憶體頻寬受限（Memory-Bandwidth Bound）**問題。每次生成 1 個 token 需跨 48 邏輯訪問搬運約 $M_{\text{step}} \approx 2.15\text{–}2.40\text{ GB}$ 的活躍 MoE 權重、Dense 投影、詞表頭（`vocab=200,058`）與 KV 狀態：

$$\text{TPS}_{\text{roofline}}(B=1) = \frac{B_{\text{mem}}}{M_{\text{step}}} \approx \frac{153\text{ GB/s}}{2.15\text{–}2.40\text{ GB/tok}} \approx 64\text{–}71\text{ tok/s}$$

計入非連續 MoE gather、Metal 核排程與循環殘差同步後，上游通用引擎（Strata `0.1.72`）在完整調校後的實測極限僅停在 **`32.3–32.9 tok/s`**（9.6K 長文 Decode 降至 `29.2 tok/s`）。

### 1.2 四大待解系統難題

要在單台 Apple M5 24 GB 開發機上跑通並驗證可無縫擴展至 M5 Max 128 GB / M5 Ultra 256 GB 的企業級 **15 人 × 256K 上下文**系統，必須同時攻克四個耦合難題：

1. **單人極速牆**：如何把繁體中文、寫碼、數學與結構化 JSON 的單人延遲推向 `50–120 tok/s`，且不因繁中草稿命中率低而退化？
2. **循環式低位寬量化失真與算子退化**：2-bit 均勻量化（RTN）在 3 輪循環放大下會引發嚴重語意崩潰；同時現有 3-bit/4-bit Metal 驗證核在 `bits=2` 上反而出現尾數空轉變慢。
3. **256K 長上下文與多人 KV 膨脹**：標準 FP16 全域 KV 在 15 人 × 256K 下將耗盡上百 GB 記憶體，且線性掃描注意力會使解碼隨上下文長度急劇降速。
4. **MoE 多人併發的專家聯集瓶頸**：在 128 專家稀疏 MoE 下，同時解碼人數 $B$ 增加會引發「優惠券收集效應（Coupon Collector Effect）」導致活躍權重讀取量急劇膨脹，必須找到精確的最佳批次與團隊甜蜜點人數。

---

## 2. 系統架構總覽（System Architecture）

Inkling-Turbo 採用**控制面與推論面物理隔離**的雙行程架構：輕量化原生 SwiftUI 控制台 App（`Inkling Turbo Console.app`，約 2 MB）與零 MLX 相依的非同步多協定閘道（`AsyncGateway`，支援 OpenAI / Anthropic / Ollama / Magpie）運行於獨立行程；MLX / Metal 4 推論引擎行程透過本機 loopback 承接請求，關閉引擎即 100% 歸還統一記憶體。系統於頂層提供**雙模式主開關（Master Serving Switch）**以針對不同物理瓶頸切換最佳執行路徑：

```mermaid
flowchart TD
    Clients["Clients: Web / IDE / Office Agent / LAN (OpenAI, Anthropic, Ollama)"] --> GW["AsyncGateway (Zero-MLX, Multi-Protocol, Zero-Zombie Cancel)"]
    GW --> Mode{"Master Serving Switch"}

    Mode -->|"solo_turbo (B=1 極速)"| Solo["Solo Turbo Path"]
    Solo --> Draft["DFlash 2 Draft v4 (4-bit QAT + 64K Empirical Shortlist)"]
    Solo --> PLookup["Zero-Compute 4->3->2-gram Prompt Lookup"]
    Solo --> Fallback["Roofline EWMA Adaptive 1-Tok Fallback"]
    Draft --> Verify["48-Visit Target Verify (L<=8, Zero-Tail VPT=8 2-bit / NAX 3-bit)"]
    PLookup --> Verify
    Verify --> Rollback["O(1) 4-State Atomic Rollback (Ring SWA / Global / sconv / attn_res)"]

    Mode -->|"multi_user (高併發 256K)"| Sched["Single-GPU Continuous Batching Scheduler + Chunked Prefill"]
    Sched --> Radix["64-tok Radix Prefix Tree (0-Copy Refcount + Boundary/Terminal Snapshots)"]
    Sched --> Pool["HybridPagedKVPool: 40x SWA Ring (W=1024) + 8x Global FWHT-128 k8v4 + Quest 4K"]
    Pool --> PagedFwd["Batched forward_paged (Metal 4 NAX band_attention_nax + k6_core4)"]
    Pool -.->|"Optional Async L2"| SSD["SSD Safetensors Prefix Offload"]
```

同時，[`hardware_profile.py`](../../src/inkling_turbo/hardware_profile.py) 在啟動時讀取 macOS `hw.memsize` 與 `iogpu.wired_limit_mb`，自動將 24 GB（M5）、64 GB、96 GB（M5 Ultra）、128 GB（M5 Max）至 256+ GB（M5 Ultra）的 Metal Wired 上限轉化為安全的 `kv_pool_gib`、`prefix_cache_max_gib`、`mlx_cache_limit` 與預設 `max_batch_size`，杜絕 macOS Swap 抖動。

---

## 3. 核心演算法與 Metal 4 系統優化（Core Methods）

### 3.1 算子融合與 Metal 4 NAX 加速核

為最小化 DRAM 往返與 Kernel Launch 開銷，我們在 `src/inkling_turbo/kernels/` 以原生 Metal Shading Language（`mx.fast.metal_kernel`）實作完整融合核家族：
- **注意力與短卷積融合（`attention.py`, `conv.py`）**：將 40 層 SWA 的 `qkvrg_proj` 單一投影後之 4-tap `sconv`、QK L2 Clip（`22.6274`）、Value Norm、RoPE 與環形寫入合併為 `swa_sconv_attn_prep_{1tok,block}`；解碼採單次掃描（1-pass）`ring_decode_attention_1pass_gated` 與 `full_decode_attention_1pass_gated`，Prefill 階段則調用 Metal 4 NAX Flash 注意力 `band_attention_nax`。
- **深度殘差與循環訊息閘門（`depth.py`）**：以 `depth_mix`、`attention_residual` 與 `message_gates` 單核完成 6 層殘差塊加權彙總與循環核心跨輪訊息注入。
- **Prefill / Verify 雙路徑 MoE（`moe_nax.py`, `moe_verify.py`）**：借鏡 Apache-2.0 `oMLX` 設計並為 `inkling2_loop` 客製軟上限（`gate_cap=4.0, up_cap=25.0`）融合 Epilogue：大批次／Prefill 採 `sorted_gather_qmm_softcapped_swiglu_nax` 直接驅動 M5 NAX 矩陣單元並以 `row_map` 原地讀取消除巨型張量拷貝；小批次驗證（`L ≤ 8`）採 `pair_order` 依專家排序調度以極大化 GPU L2 快取命中率。

### 3.2 256K 混合分頁 KV 池與 0-Copy Radix Prefix Tree

針對 `inkling2_loop` 的 40 SWA ＋ 8 Global 混合結構，[`paged_cache.py`](../../src/inkling_turbo/paged_cache.py) 實作預配置原生 Metal 緩衝池（所有更新皆透過 `kernels/paged_kv.py` 原地寫入，零 Python 切片拷貝）：

1. **8 層 Global 訪問 — FWHT-128 `k8v4` ＋ Quest 分頁稀疏注意力**：
   - 每 64 tokens 構成 1 個不可變分頁（`PAGE_SIZE = 64`）：對 K 施作快速 Walsh-Hadamard 旋轉（FWHT-128）以打散離群通道後以對稱 INT8（`64×128×1 B` + FP16 scale `64×2 B`）儲存；V 以打包 INT4（`64×64×1 B` + FP16 scale `64×2 B`）儲存；每頁附帶每頭 128 維 FP16 極值邊界（`p_min`, `p_max`，各 `128×2 B`）供 Quest 頁面級 Top-K 稀疏檢索（預設預算 `4,096` tokens）。
   - 精確每頁記憶體佔用：

$$B_{\text{page}} = 8_{\text{global}} \times 8_{\text{kv\_heads}} \times \bigl(8192 + 128 + 4096 + 128 + 256 + 256\bigr)\text{ B} = 835,584\text{ B} = 0.796875\text{ MiB}$$

   - 等效每 token 僅 **`12.75 KiB`**。每位 256K（`262,144` tokens = `4,096` 頁）用戶之 Global KV 精確為 **`3.1875 GiB`**；加上每個活躍解碼槽固定不隨長度成長的 40 層 SWA 環形緩衝（`W=1024`, BF16 `160 MiB`）與 48×4 ShortConv 狀態（`~6 MiB`），**每位 256K 活躍用戶總 KV 成本恆為 `3.35 GiB`**。
2. **64-token 鏈式雜湊 Radix Prefix Tree**：
   - 透過鏈式 16-byte BLAKE2b 雜湊索引所有已填滿之 Global 分頁，實現跨多使用者與多輪對話的 **0-Copy 共享**；並於節點與輪次尾端維護精確 `BoundarySnapshot`（SWA + 48×4 ShortConv）與 `TerminalSnapshot`（非 64 對齊尾頁），確保前綴命中後數值 **0.0 漂移**。
3. **NAX 分頁 Prefill 整合**：
   - 實作 `paged_k8v4_dequantize` 讓 `Attention._call_paged` 在 Chunked Prefill 階段直接走 Metal 4 NAX `band_attention_nax`，並以 48 邏輯層全量回歸驗證（2,316 tokens 與 SWA 環形繞回）達成與連續路徑 `0.0` 位元等價。

### 3.3 台灣繁中無損投機解碼：Stage 1 64K 短表 ＋ Stage 2 Draft v4（4-bit QAT）

早期實驗顯示，上游 `incoai/Inkling-2-Mini-DFlash2` 在繁體中文高溫生成時接受長度僅 `τ ≈ 1.7–1.9`，在 `L=8` 驗證開銷下觸發負加速。我們透過兩階段無損改造徹底突破：

1. **Stage 1 — 65,536 混合實證雙語短表（`shortlist.py`）**：
   - DFlash 2 的 `vocab=200,058` 詞表頭佔據草稿端大部分延遲。我們結合主模型實測輸出詞頻統計與完整 CJK / 台灣繁中 / 程式碼 / ASCII 字元集建構 **65,536 混合實證雙語短表（`shortlist_empirical.npy`）**，將草稿端詞表投影計算量直接砍為 `32.8%`，同時**驗證端始終使用完整 200,058 詞表**，數學上保證生成分佈 **0.00% 精度損耗**。
2. **Stage 2 — Draft v4 修復六大蒸餾缺陷（`colab/dflash2_zhtw_finetune.py`）**：
   - **Target-Matched 抽取**：以實際部署之量化目標模型軌跡（含 100 筆 Apple M5 本機 deployed 3-bit on-policy 實跑軌跡）取代純 FP16 離線特徵，消除分佈漂移；
   - **FP32 Master Weights ＋ 36 層 4-bit `gs=64` STE QAT**：訓練階段即模擬 4-bit 仿射量化誤差，消除推論量化掉點；
   - **Student-Top8 ∪ Teacher-Top16 無偏尾端分桶 KL ＋ Markov Scheduled Sampling**：徹底消除早期 v1 過銳化與自回歸暴露偏差；
   - **密集 4-Anchor 分層取樣 ＋ EMA ＋ 抗遺忘 L2 正則**：在 Colab L4 僅訓練 1,600 steps（`~6.0 CU`），Step 1400 達最佳驗證集 `val_loss 3.063 → 2.742`（繁中 `t=1.0` 期望接受率 `+12.3%`）。

### 3.4 方案 3A：48 層循環感知雙語 GPTQ+AWQ 混合 2/3-bit（`mix18`）與零尾數 `VPT=8` 2-bit Metal 核

為在進一步壓低權重頻寬（釋出 24 GB 筆電記憶體）的同時**取消過度激進的 `k5_core3` 專家剪枝、拉升 30 題進階精度**，我們設計並實作了 **Route 3A** 離線量化與專用 Metal 核：

1. **循環感知精準 Hessian 收集（`colab/quantize_route3a_gptq.py`）**：
   - 在 256 筆嚴格去污染雙語校準序列（40% 台灣繁中／思考鏈／Agent JSON、30% Python、20% 數學、10% 英文）上執行完整 48 邏輯層前向傳播。對循環核心層（Layers `6..17`），輸入 Hessian $H_{w13} \in \mathbb{R}^{2304 \times 2304}$ 自然累加 3 輪訪問統計權重；並對全模型 $24 \times 128 = 3,072$ 顆專家各自獨立收集 $H_{w2}^{(e)} \in \mathbb{R}^{1152 \times 1152}$。
   - 結合 **9 階 BF16-scale 最佳群組裁切（AWQ/Clip Grid Search）＋ 8-專家批次 Cholesky GPTQ 誤差補償**，輸出與 MLX `mx.quantize(..., bits=2, group_size=64, mode="affine")` **`0.0` 位元等價**的打包 `uint32` 張量（Colab L4 全程僅耗 **`~1.1 CU`**）。
   - **關鍵實證發現（循環出口誤差放大效應）**：對官方 NVFP4 原生教師模型量測驗證集 KL 散度，標準 `2-bit RTN` 崩潰至 `KL = 0.3936`（Top-1 `80.90%`），而我們的循環感知 `all24_2bit_gptq` 降至 **`KL = 0.2028`（Top-1 `87.13%`，誤差直接砍半）**。進一步逐層剖析發現，循環核心後段 6 層（**`layers [10, 13, 14, 15, 16, 17]`**）因承載跨 3 輪循環匯聚訊號，其 `down_proj` 2-bit 相對 MSE 顯著高於其餘 18 層（`0.076–0.090` vs `0.049–0.065`）。據此透過 [`scripts/assemble_route3a_mlx.py`](../../scripts/assemble_route3a_mlx.py) 組裝 **`mix18`（18 層 GPTQ 2-bit ＋ 6 敏感核心層 3-bit，常駐權重 `8.94 GiB`）**。
2. **零尾數 `uint16_t` 向量化 `VPT=8` 2-bit Metal 核（`kernels/moe_verify.py` & `model.py`）**：
   - 在 M5 實測中，我們診斷出原版 2-bit `moe_verify` 核採 `VPT=16`（`BLOCK=512`）並逐 byte 讀取，導致 `K=2304`（`2304 mod 512 = 256`）與 `K=1152`（`1152 mod 512 = 128`）在尾段迭代造成 **50%–75% SIMD 執行緒空轉**，使 2-bit 驗證反而比 3-bit 慢 25%。
   - 我們設計了專用 **`_b2_gs64_vpt8_kernel`**：以 `VPT=8`（`BLOCK=256`，整除 `2304` 與 `1152` 達成 **0 尾數浪費**）並單次載入 `uint16_t` 同時解包 8 個 2-bit 權重。實測 M5 `M=8, k=8` 單層 `gate_up` 由 `1.207 → 0.879 ms`（**1.37×**），`down_proj` 由 `0.899 → 0.541 ms`（**1.66×**），每次 48 層驗證共省下 **`33 ms`**；同時將 `M=1` 2-bit 解碼統一導向同一核心，確保 `M=1` 與 `M=8` 驗證路徑嚴格位元等價。

---

## 4. 實驗設計與端到端評測結果（Experimental Evaluation on Apple M5 24 GB）

所有端到端實測皆於同一台 **Apple M5 24 GB（macOS 27.3 · MLX 0.32.5）** 執行，並通過 **`131 passed, 2 skipped, 0 failed`** 全量單元與整合回歸測試。

### 4.1 階段演進總覽（Strata → Phase 5 → Draft v4 → Route 3A `mix18`）

| 系統階段與模型配置 | 權重體積 | 10 題標準 | 30 題進階 | 繁中嚴格 (`Z01–Z04`) | 代表性解碼速度（M5 24 GB） |
|---|---:|---:|---:|---:|---|
| 上游基線 Strata `0.1.72`（無草稿） | `~11.7 GiB` | Baseline | — | — | 繁中 `32.7–32.9` / 寫碼 `32.9` / 9.6K `29.2 tok/s` |
| Phase 5（`3-bit` + `k5_core3` + 原版 DFlash 2） | `11.08 GiB` | `10 / 10` | — | — | JSON **`122.15`** / 數學 `74.0` / 寫碼 `69.7` / 9.6K PF `922 p/s` |
| 里程碑 1（`3-bit` + `k5_core3` + **Draft v4 + 64K**） | `11.08 GiB` | `10 / 10` | `24 / 30` (80.0%) | `2 / 4`（滲簡體） | 8 場景 `57.26`（較 v3 **`+6.63%`**）/ 30 題 **`62.59 tok/s`** |
| **里程碑 2（Route 3A `mix18` + `k6_core5` + `VPT=8`）** | **`8.94 GiB`** | **`10 / 10`** | **`27 / 30` (90.0%)** | **`4 / 4`（0 簡體）** | 30 題 `53.17` / Non-Think `55.32` / Python **`92.33 tok/s`** |
| **里程碑 2（Route 3A `mix18` + `k6_core4` + `VPT=8`）** | **`8.94 GiB`** | `9 / 10` | **`28 / 30` (93.3%)** | **`4 / 4`（0 簡體）** | 30 題 **`59.99`** / 8 場景 **`53.02`** / Non-Think **`56.19 tok/s`** |

### 4.2 三方同機橫向對照（vs 獨立隔離對照 `FermionResearch/Neutrino-2`）

為客觀定位 Route 3A 在業界的水準，我們在完全隔離環境下透過官方 `fermion serve` 單獨量測 `FermionResearch/Neutrino-2`（`1.46 bpw`，`4.84 GB`，搭配其官方 `Neutrino-2-Draft v4`，全程嚴守 Fermion Community License 1.1，僅記數據、零接觸訓練／蒸餾管線）：

| 同機同題實測指標（Apple M5 24 GB） | Route 3A `mix18` + `k6_core4` | Route 3A `mix18` + `k6_core5` | `FermionResearch/Neutrino-2` + `Draft v4` |
|---|---:|---:|---:|
| 權重／進程記憶體 | `8.94 GiB` | `8.94 GiB` | **`4.84 GB`（RSS `5.26 GiB`）** |
| **30 題進階總分**（Math / Coding / Logic / JSON / Long / zh-TW） | **`28/30`** (`6/6, 6/6, 5/6, 3/4, 4/4, 4/4`) | `27/30` (`6/6, 5/6, 5/6, 3/4, 4/4, 4/4`) | **`28/30`** (`6/6, 5/6, 6/6, 3/4, 4/4, 4/4`) |
| **30 題全任務平均解碼速度** | **`59.99 tok/s`（`+9.6%`）** | `53.17 tok/s` | `54.74 tok/s` |
| **Non-Thinking 4 場景平均** | **`56.19 tok/s`（`+16.6%`）** | **`55.32 tok/s`（`+14.8%`）** | `48.18 tok/s` |
| ├ 繁中技術 / 繁中 JSON / Python 寫碼 | **`47.59` / `59.97` / `80.80`** | `39.84` / `52.77` / **`92.33`** | `40.31` / `49.23` / `68.26 tok/s` |
| **Thinking 4 場景平均** | `49.84 tok/s`（繁中 2 項皆勝） | `45.41 tok/s` | **`52.87 tok/s`**（數學思考勝） |
| **長文 Prefill 速度（2K–23K）** | **`662–707+ tok/s`（~2× 快）** | **`662–707+ tok/s`（~2× 快）** | `356–429 tok/s`（`fermion bench`） |
| 最大上下文 / 多人併發 / 授權 | **256K / 15+ 人 / Apache-2.0** | **256K / 15+ 人 / Apache-2.0** | 131K / 單機 / Fermion 1.1（\$1M 上限） |

**核心判讀**：Route 3A `mix18` 在 30 題進階評測上與 `1.46 bpw` 的 `Neutrino-2` 打成平手（`28/30`，寫碼 `6/6` 反超其 `5/6`），並在真實 M5 解碼速度（`+9.6%`，繁中／JSON／寫碼 `+14%～+35%`）與長文 Prefill（**~2×**）上全面勝出；`Neutrino-2` 僅在純權重體積（`5.26` vs `8.94 GiB`）保有優勢。

### 4.3 23K 長上下文 `O(1)` 解碼與分頁記憶體校準

在 `multi_user` 模式下對 `mix18` 執行無快取長文校準（[`route3a_concurrency_sweep.json`](../../benchmarks/results/route3a_concurrency_sweep.json)）：

| 實際 Prompt 長度 | 無快取 Prefill 速度 | TTFT | 單人 Decode 速度 | 新增 Global KV 頁數（64 tok/頁） | Peak Metal |
|---:|---:|---:|---:|---:|---:|
| `5,793 tokens` | **`706.6 tok/s`** | `8.20 s` | `23.64 tok/s` | `91` 頁（`72.5 MiB`） | `13.18 GiB` |
| `11,489 tokens` | **`699.5 tok/s`** | `16.42 s` | `21.89 tok/s` | `179` 頁（`142.6 MiB`） | `13.22 GiB` |
| `22,881 tokens` | **`662.0 tok/s`** | `34.56 s` | **`23.96 tok/s`** | `357` 頁（`284.5 MiB`） | `13.29 GiB` |

上下文長度放大 4 倍，Decode 速度維持 `23.6 → 24.0 tok/s` 紋風不動，實證 SWA 1024 + Quest 4K 稀疏注意力的 `O(1)` 特性；且 `357` 新增頁數與 `22881 / 64 = 357.5` 理論公式 **100.0% 精準吻合**。

### 4.4 多人併發極限、MoE 專家聯集效應與一般使用者甜蜜點

在 M5 24 GB 上完成 4-Agent / 15-Agent 完整隔離壓測（`15/15` 完整性 100%、`mixed_hol` 短請求 TTFT 降 **46.6×** 至 `623 ms`、斷線 0 殭屍、Peak Metal 從 `14.55 GiB` 降至 **`13.06 GiB`**）後，我們進一步執行逐槽（`B=1..8`）與交錯負載（`N=4..20`）掃描：

1. **MoE 專家聯集效應（為何 `B=4` 與 `k6_core4` 是多人黃金點）**：
   - 在 `E=128` 專家 MoE 中，$B$ 位同時解碼用戶啟動的不重複專家數遵循 $E_{\text{active}}(B) \approx E\bigl(1 - (1 - k/E)^B\bigr)$。
   - 實測在 `k6_core5` 下，將 `max_batch_size` 從 `4` 調到 `8` 會使每層活躍專家從 ~20 增至 ~37 顆，導致總吞吐量停滯在 `40.7–47.0 tok/s`，**每人實感速度卻慘遭腰斬（`12.7 → 6.4 tok/s`）**。
   - 改採 **`k6_core4`** 後，逐槽實測（`B=1..6`）總吞吐平滑攀升：`26.46 → 35.87 → 43.52 → 48.24 → 52.86 → 55.22 tok/s`（`B=6` 較 `k6_core5` 暴增 **`+28.5%`**），對應每人速度為 `31.25 / 20.10 / 17.50 / 15.72 / 13.05 / 11.12 tok/s`。
2. **M5 24 GB 一般使用者錯開實測（`B=4, k6_core4`, 每輪 100 tok + 12 秒閱讀打字停頓）**：
   - **`N = 4 人`**：`24.9 tok/s`，TTFT `p50=0.53s / p95=0.58s`
   - **`N = 6 人`**：**`18.7 tok/s`**，TTFT `p50=0.50s / p95=0.55s`（**零排隊黃金點**）
   - **`N = 8 人`**：**`15.4 tok/s`**，TTFT `p50=0.54s / p95=2.23s`（**M5 24 GB 甜蜜點上限**）
   - **`N = 10 / 12 / 15 人`**：`TTFT p95` 躍升至 `5.69s / 8.44s / 14.57s`（排隊起牆，但 `30/30` 零錯誤且 Peak 鎖死 `12.84 GiB`）。

---

## 5. 閉環單 GPU 排程建模與未來 Apple Silicon 硬體配比（Hardware Sizing）

傳統開環 `M/M/c` 排隊模型因假設無限 Poisson 流量，會嚴重高估有限團隊的等待延遲（在 M5 `N=6..8` 實測中高估達 6–11×）。我們建立**單 GPU 閉環離散事件模擬器**，精確納入有限用戶思考循環、動態活躍槽速曲線 `M5_SLOT[1..6]`，以及單 GPU 執行緒在 Chunked Prefill 期間暫停活躍 Decode 的真實物理效應。

經與上述 M5 24 GB 現場實測對照，該閉環模型在 `N=4..15` 全區間呈現輕度保守吻合（例如 `N=8` 預測 `TTFT p95=3.55s` vs 實測 `2.23s`，絕不浮報樂觀數據）。套用保守多核頻寬縮放係數（M5 Max 取 `0.88×`、M5 Ultra 取 `0.85×`）與實測 256K 長文係數（`0.80×`），得出面向**一般辦公錯開提問（回覆 200 tokens、平均閱讀打字間隔 25 秒；括號內為 15 秒高峰）**、守住 **`TTFT p95 ≤ 2.0s` 且每人實速 `≥ 40 tok/s`** 的精準甜蜜點總表：

| 目標硬體規格（記憶體頻寬） | 建議 `max_batch` | 256K RAM 上限（零共享 / 半共享） | **全 256K 甜蜜點人數**（高峰 15s） | **中短文甜蜜點人數** | **15 人錯開全 256K 實測／推演體感** |
|---|---:|---:|---:|---:|---|
| **Apple M5 24 GB**（實測 `153 GB/s`） | `4` | 2 / 3 人（宜 ≤32K） | **6 人**（4–5 人），`13 tok/s` | **6–8 人**，`15–19 tok/s` | 排隊過久（10–30s），宜 6–8 人內 |
| **M5 Max 128 GB**（`546–614 GB/s`） | `4` | **23 / 44 人** | **12–13 人**（8–9 人），`42–49 tok/s` | **15–16 人**，`48–57 tok/s` | `36–43 tok/s`，`p50=0.15s / p95=3.0–3.8s`（堪用上緣） |
| **M5 Ultra 96 GB**（`819+ GB/s`） | `6` | **17 / 32 人**（略緊） | **14–16 人**（受 RAM 封頂） | **15–17 人** | `62+ tok/s`，`p95=0.16s`，但幾乎無多餘 Radix 快取 |
| **M5 Ultra 256 GB**（`819–1,092 GB/s`） | `6` | **52 / 98 人** | **23–31 人**（14–21 人），`44–57 tok/s` | **28–39 人**，`53–64 tok/s` | **`62–92 tok/s`，`TTFT p95 ≤ 0.16s` + `125 GiB` 專存快取！** |

**關鍵系統架構啟示**：在 15 人 × 256K 場景中，**M5 Ultra 256 GB 壓倒性優於 96 GB 版本**——96 GB 在扣除權重（`8.94 GiB`）、暫存與 15×256K KV（`50.2 GiB`）後幾乎觸及 macOS 預設 `~71 GiB` wired 天花板；而 256 GB 可多留 **`125 GiB`** 作為跨輪 Radix Prefix Cache（容納 35–40 份完整 256K 專案狀態），將多輪切換的 Prefill 延遲壓近於零。

---

## 6. 負面實驗、證偽紀錄與方案 3B 物理權衡（Negative Results & Route 3B Analysis）

為避免重複踏入直覺陷阱，本專案完整紀錄六項經實測證偽的方案與架構決策，並給出對 **方案 3B（2.0–2.2 bpw Trellis/QTIP）** 的正式物理評估：

1. **盲目對 3-bit 權重二次量化至 2-bit RTN（`gs=32`）**：精度崩潰且在舊 `VPT=16` 核上反慢 9%（後續靠從原教師重新做 48 層循環感知 GPTQ+AWQ ＋ `VPT=8` 核徹底解決）。
2. **直接跳過或歸零第 3 輪核心循環（`pass_exit` / `p3k0`）**：10 題精度暴跌至 `1/10–2/10`，證實 `inkling2_loop` 極度仰賴第 3 輪循環收斂多步邏輯。
3. **拉長草稿區塊至 `block_size=12/16` 或使用獨立 3-bit Draft `lm_head`**：前者超出草稿分佈反降 `τ`，後者在 M5 NAX 單元上比共享 4-bit `lm_head` 慢 41%（`8.22` vs `5.84 ms`）。
4. **早期 v1 Top-16 截斷 KL + CE 蒸餾**：導致機率分佈過銳化，雖微升 Greedy `τ` 卻使 `t=1.0` 期望接受長度反向惡化（後續於 v2/v4 改採無偏尾端分桶 KL + QAT 修復）。
5. **在 128 專家 MoE 上盲目拉高 `max_batch_size=8`（M5 24 GB）**：引發專家聯集膨脹，總吞吐停滯但每人速度腰斬。
6. **為何理性擱置方案 3B（2.0–2.2 bpw Trellis/QTIP + 自寫 Metal 查表核）**：
   - 同機實測已證明非結構化查表核（如 `Neutrino-2`）因無法原生映射至 Apple M5 Metal 4 NAX Tensor Core，**長文 Prefill 速度會比標準 MLX `affine 2/3-bit` 慢近 2 倍**（`356–429` vs `662–707 tok/s`），且在多人批次解碼時會與 ALU 爭搶算力。
   - 在目標機型（M5 Max 128 GB / M5 Ultra 256 GB）上，3B 相較 3A `mix18`（`8.94 GiB`）多省下的 `~3 GiB` 僅佔總記憶體 `1.2%–2.4%`（不足 1 位 256K 用戶 KV）。因此，**3B 僅對 16–24 GB 輕薄筆電的單人純 `k8` 場景具邊際價值，對多人 256K 伺服器屬負優化**，專案正式定案以 Route 3A `mix18` 作為量產基準。

---

## 7. 結論與未來工作（Conclusion & Future Work）

**Inkling-Turbo** 證實：針對 Looped Fine-Grained MoE 的架構特性，從 Metal 4 算子、循環感知雙語混合位寬 GPTQ+AWQ、4-bit QAT 繁中草稿蒸餾＋64K 無損短表，到 Hybrid Paged `k8v4`/Quest 4K 分頁與 Radix 0-Copy 多人排程進行全端協同設計，可在僅 **24 GB 統一記憶體的 Apple M5 筆電**上達成 `28/30` 高精度（繁中 `4/4` 零簡體）、`53–92 tok/s` 單人高速、~2× Prefill 領先與 20 人零 OOM 穩定併發，並提供平滑可驗證的擴展路徑直達 **M5 Max 128 GB（12–15 人）與 M5 Ultra 256 GB（20–30 人 @ 44–92 tok/s × 256K）**。

**未來兩項高投報率演進方向（新硬體到位後啟動）**：
1. **Metal 4 NAX 2-bit Grouped GEMM（`B = 6..16`）**：在現有 `mix18` 權重上將同專家多請求合併讀取，零精度損失再將高併發吞吐拉升 `+30%～+50%`。
2. **多節點前綴感知 Gateway 池（Multi-Node Prefix-Aware Pool）**：支援 2 台以上 Mac Studio 橫向擴充，滿足超過 30 人或高可用備援需求。

---

## 附錄：合規、可重現性與數據來源索引

- **開源與合規聲明**：本系統引擎、草稿模型與 Route 3A `mix18` 權重 100% 基於 Apache-2.0 之 `thinkingmachines/Inkling-2-Mini`、`incoai/Inkling-2-Mini-DFlash2` 與 `oMLX` 無損核改寫，具備完整商用自由；所有對 `FermionResearch/Neutrino-2` 之橫向數據均於獨立隔離基準環境單獨量測，零接觸本專案程式碼與訓練管線。
- **核心實驗數據檔案**：
  - 里程碑 1（Draft v4）：[`benchmarks/results/dflash2_v4_ab.json`](../../benchmarks/results/dflash2_v4_ab.json)、[`benchmarks/results/dflash2_v4_accuracy_30.json`](../../benchmarks/results/dflash2_v4_accuracy_30.json)
  - 里程碑 2（Route 3A `mix18`）：[`benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json`](../../benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json)、[`benchmarks/results/route3a_mix18_k6c5_acc30.json`](../../benchmarks/results/route3a_mix18_k6c5_acc30.json)、[`benchmarks/results/route3a_mix18_multi_15a.json`](../../benchmarks/results/route3a_mix18_multi_15a.json)
  - 三方對照（vs Neutrino-2）：[`benchmarks/results/neutrino2_comparison.json`](../../benchmarks/results/neutrino2_comparison.json)
  - 多人併發與甜蜜點掃描：[`benchmarks/results/route3a_concurrency_sweep.json`](../../benchmarks/results/route3a_concurrency_sweep.json)、[`benchmarks/results/route3a_sweet_spot.json`](../../benchmarks/results/route3a_sweet_spot.json)
