# Inkling-Turbo 專案進度與里程碑總帳（Progress Ledger）

[English](../en/PROGRESS_LEDGER.md) | **繁體中文** | [简体中文](../zh-CN/PROGRESS_LEDGER.md)


- **最後更新**：2026-12-30（`v0.2.0` 正式發布）
- **倉庫分支**：`main`（`https://github.com/ckijficqstrvy/inkling-turbo.git`）
- **實測基準機**：Apple M5 24 GB Unified Memory（`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5）
- **目前狀態**：**量產就緒（`v0.2.0` Unified Auto-Turbo：Route 3A `mix18` + 分組 2-bit 核 + `multi_user` 低併發 Draft v4 + 1-Token 自評路由 + 動態 `k4→k5→k6` + 新版 SwiftUI 控制台）**

---

## 一、現行部署快照（Active Production State）

| 項目 | 現行配置／版本 | 驗證狀態 |
|---|---|---|
| **現役主模型** | `models/inkling2-mini-mlx-3a-mix18`（18 層 GPTQ+AWQ 2-bit + 6 核心敏感層 3-bit，`8.94 GiB`） | 預設 **`k6_core4`**（`9/10` + `28/30` @ `59.99 tok/s`）；可選 `k6_core5`（`10/10` + `27/30` @ `53.17 tok/s`），40 題合計同為 `37/40` |
| **預設思考路由** | `default_reasoning_effort=auto`（1-Token 自評 [`self_router.py`](../../src/inkling_turbo/self_router.py)＋啟發式備援＋[`uncertainty.py`](../../src/inkling_turbo/uncertainty.py) 中途升檔） | 8 領域 24 題實測 **`24/24`（100%）@ `75.1 tok/s`**；精簡 FP16 前綴快取 `50.2 MiB`（`123–185 ms`）；UI 顯示即時 `GPU K=4/5/6` 徽章 |
| **原版 3-bit 備份** | `models/VisualInference--Inkling-2-Mini-MLX-3bit`（`11.08 GiB`） | 完整保留供回歸與對照 |
| **現役草稿模型** | `models/inkling2-dflash2-zhtw`（Stage 2 Draft v4，4-bit STE QAT，SHA256 `08008414905fb13d`） | `+6.63%` 溫控 A/B 勝過 v3，Greedy 位元等價 |
| **草稿詞表短表** | `shortlist_empirical.npy`（`65,536` 混合實證雙語短表，驗證端仍為完整 200,058） | 0.00% 精度損失 |
| **服務雙模式** | `solo_turbo`（單人極速＋Draft v4）／ `multi_user`（連續批次＋Hybrid Paged KV＋Radix 0-Copy） | 整合於 ``Inkling Turbo Console.app`` |
| **自動化回歸** | `.venv/bin/pytest tests/ -q` | **`246 passed, 2 skipped, 0 failed`** |
| **雲端 Colab 帳本** | **0 台運行中 Runtime**（已全數 `delete_runtime`） | 累計耗約 `~7.1 / 100 CU`（Draft v4 `~6.0` + 3A `~1.1`） |

---

## 二、全期階段進度總表（Phase 0 → Final）

| 階段 | 關鍵里程碑／Git 標籤 | 核心交付 | 代表性實測結果（M5 24 GB） | 狀態 |
|---|---|---|---|---|
| **Phase 0–1c** | MLX 底座 + Metal 4 融合核 + `d4h4` | 零拷貝 Ring SWA、4 狀態 O(1) 回滾、MSL 融合核、`d4h4` 量化 | 繁中 `32.6 tok/s`、JSON `35.1 tok/s`、9.6K Prefill `556 p/s`、`10/10` | **完成** |
| **Phase 2–4B** | DFlash 2 區塊草稿 + `k5_core3` + 專核 | 6.5× Draft 選擇器核、Prompt Lookup、Adaptive EWMA 回退 | 繁中 `41.4`、寫碼 `66.0`、數學 `74.5`、JSON `97.5 tok/s`、`10/10` | **完成** |
| **Phase 5** | 整合 `oMLX` 無損 NAX / Verify 核 | `moe_verify` L2 聚合、`moe_nax` + Softcapped SwiGLU、`chunk=2048` | JSON **`122.15`**、寫碼 `69.65`、9.6K Prefill **`922.3 p/s`**、`10/10` | **完成** |
| **Phase 6–10** | 256K `k8v4` + Quest 4K 稀疏注意力 | FWHT-128 `k8v4` 分頁 KV、Quest 64-tok 頁面 Top-K、防 36 GiB Cache 膨脹 | 256K Decode 維持 `O(1)` 不掉速、`3.35 GiB / 位 256K` | **完成** |
| **Multi-User** | `58d0cec` 高併發多人服務引擎 | `HybridPagedKVPool` + Radix Prefix Tree + `AsyncGateway` + NAX 分頁注意力 + 控制台主開關 | 4-Agent `mixed_hol` TTFT 降 **46.6×**（`623 ms`）、斷線 `0` 殭屍 | **完成** |
| **Stage 1** | `58d0cec` 無損短表與 `M=1..16` 核 | 64K 雙語短表架構、T>0 Top-k 穩定性、`M=1..16` 泛化驗證核 | 0.00% 精度損失，為 Stage 2 鋪路 | **完成** |
| **Stage 2** | `3f35c84` (`milestone-20261226-draft-v4`) | Colab L4 Draft v4（修復 6 項缺陷：4-bit QAT / Scheduled Sampling / 4-Anchor）+ 64K 實證短表 | 8 場景 **`+6.63%`**、30 題均速 **`62.59 tok/s`**（`+10.3%`）、`10/10` | **完成** |
| **Route 3A** | `09e3f6c` (`milestone-20261226-route3a`) | 48 層循環感知雙語 GPTQ+AWQ `mix18`（`8.94 GiB`）＋ 零尾數 `uint16_t` `VPT=8` 2-bit Metal 核 | 30 題 **`28/30`（93.3%）@ `59.99 tok/s`**；繁中 **`4/4` 零簡體**；15-Agent `15/15` @ `13.06 GiB` | **完成** |
| **3-Way 對照** | `9dafdfb` 獨立對照 `Neutrino-2` | 同機同題獨立實測 `FermionResearch/Neutrino-2`（合規隔離、無訓練接觸） | `mix18` 精度 `28/30` 平手、解碼快 **`+9.6%～+35%`**、Prefill 快 **~2×** | **完成** |
| **併發甜蜜點** | `b28714e` → `af79a01` 併發與配比掃描 | `B=1..8` 逐槽拐點、`N=4..20` 交錯負載、23K KV 校準、單 GPU 閉環模擬 | M5 甜蜜點 **6–8 人**；Max 128G **12–15 人**；Ultra 256G **20–30 人** | **完成** |
| **Route 3B** | 2.0–2.2 bpw Trellis/QTIP + 自寫 LUT 核 | 評估報告已定案 | 實證非 NAX LUT 核會讓 256K Prefill 慢近 2 倍，對 Max/Ultra 多人屬負優化 | **理性擱置** |
| **文件與論文** | 完整技術論文 + 文件補齊 | `README.md`、`docs/zh-TW/PROGRESS_LEDGER.md`、`docs/zh-TW/PAPER_INKLING_TURBO_2026.md` | 全專案數據、公式、圖表與原始檔對齊一致 | **完成** |
| **Auto Router** | `5c8afd9` 自動難度路由與 Sticky KV | Route A `effort_router.py`、`exact_effort=True` 自檢修復、`StickyEffortCache`＋JSONL 回填、UI 膠囊標籤、預設切 `k6_core4`＋`auto` | 日常 6 題 **`1.63×`（省 54% tokens）**、`40` 題 **`37/40`** 平手、`pytest 136 passed` | **完成** |
| **安全加固 `v0.1.1`** | `v0.1.1` 安全加固與授權合規 | `:18088` `0600` 隨機 Bearer Token（Python＋SwiftUI）、SSRF 轉址／CGNAT／IPv6 與 MCP 協定防護、`safety.py` 補漏（`pytest`/`find`/`sed`/`search_text`/`$HOME`）、無金鑰 CORS 收斂、`0700` KV Offload、Vision 50MP 防炸彈、Colab 安全載入、移除第三方 `genoffice` skill | 安全與閘道測試 `22 passed`、Vision／Colab `7 passed`、macOS 控制台重編簽署通過 | **完成** |
| **正式版 `v0.2.0`** | `v0.2.0` 全自動混合引擎、三層自評與全新控制台 | Multi-Row 分組 2-bit `VPT=8` 核（`1.05×–1.17×`）、`multi_user` `B=1` 分頁 Draft v4（**`63.84 tok/s`**）、1-Token 模型自評（精簡 FP16 前綴快取 `50.2 MiB`，`123–185 ms`）、動態三段 `k4→k5→k6`＋即時 `UncertaintyEscalator`、自適應 SWA `INT8`、`ModelBackend`（`Inkling2`/`Qwen3-MoE`/`gpt-oss`）、選用 `L≤8` 樹狀草稿、全面重設計 SwiftUI 控制台（`⌘K` 指令面板、硬體一鍵最佳化、即時 `GPU K=4/5/6` 徽章）＋出廠預設切 `auto` | 8 領域 24 題 **`24/24`（100%）@ `75.1 tok/s`**（Peak `12.24 GiB`）；`multi_user` 單人 **`63.84 tok/s`**；`pytest 246 passed, 2 skipped`；`Inkling Turbo Console.app` 零警告簽署通過 | **完成** |

---

## 三、關鍵架構決策紀錄（Decision Register）

1. **決策 D1 — 以 Route 3A `mix18` 作為量產主力，暫不投入 Route 3B（Trellis/QTIP）**：
   - *依據*：在同機實測中，`mix18` 已達 `28/30`（與 Neutrino-2 平手）、繁中／JSON／寫碼速度領先 `+14%～+35%`，且原生 MLX `affine 2/3-bit` 可走 Metal 4 NAX Tensor Core，使 23K Prefill 達 `662–707 tok/s`（約為非 NAX 查表核 `356–429 tok/s` 的 **2 倍**）。在未來 128–256 GB 多人機型上，權重省 3 GB 的邊際收益遠不及 Prefill 減半的代價。
2. **決策 D2 — 多人模式預設鎖定合理同時解碼槽數（M5/Max `B=4`、Ultra `B=6`）＋ 推薦 `k6_core4`**：
   - *依據*：實測 `B=8` 在 128 專家 MoE 上造成專家聯集翻倍，總吞吐停滯但每人速度腰斬（`12.7 → 6.4 tok/s`）。鎖定 `B=4`（或 Ultra `B=6`）搭配 `k6_core4`（比 `k6_core5` 多 `+19%～+28.5%` 多人吞吐，30 題 `28/30` 最高），可確保每位正在輸出的用戶穩拿高速串流。
3. **決策 D3 — 15 人 × 256K 採購優先選 M5 Ultra 256 GB（而非 96 GB）**：
   - *依據*：每位 256K 用戶精確耗用 `3.35 GiB`（15 人零共享需 `50.2 GiB` KV + `8.94 GiB` 權重）。96 GB 機型在預設 wired 上限（`~71 GiB`）下幾乎無空間留給跨輪 Radix Prefix Cache；256 GB 則多出 `125 GiB` 專存 35–40 份完整 256K 專案快取，且一般辦公 15 人錯開使用可穩飆 `62–92 tok/s`、`TTFT p95 ≤ 0.16s`。
4. **決策 D4 — 現役本機預設改用 `k6_core4` + `default_reasoning_effort=auto` + `force_reasoning_effort=false`（暫不重訓 Draft v4）**：
   - *依據*：40 題實測 `k6_core4`（`9/10` + `28/30`）與 `k6_core5`（`10/10` + `27/30`）同為 **`37/40` 平手**，每輪耗時自 `77.5 → 71.4 ms`；`mix18 + k6_core4` 的 `τ` 已 ≥ 舊 3-bit，因此單靠重訓 Draft v4 對 `mix18` 收益有限（預估僅 `+5%～+10%`），優先以路線 A 自動路由省下簡單題思考 token（日常 6 題快 **`1.63×`**、省 **54% tokens**）並搭配單調 sticky（JSONL 回填＋SHA-256 LRU）保護 Prefix KV Cache。

---

## 四、後續路線圖（新硬體到位後才啟動）

1. **新機開箱 5 分鐘實測**：於新購 M5 Max 128 GB / M5 Ultra 256 GB 直接執行 `.venv/bin/python benchmarks/bench_sweet_spot.py`，驗證實機頻寬與甜蜜點人數，並對照 `hardware_profile.py` 自動預算。
2. **Metal 4 NAX 2-bit Grouped GEMM（零掉點多人加速王牌）**：針對 `B = 6..16` 將不同使用者路由至相同專家的權重合併讀取（取代逐 pair `gather_qmv`），預估可把單台 M5 Ultra 的多人高批次吞吐再推高 **`+30%～+50%`**。
3. **多機 Gateway 後端池（Multi-Node Pool）**：若未來團隊擴編超過 25–30 人或轉為全自動重度 Agent 群，於 `async_gateway.py` 加入多節點前綴感知負載平衡（Prefix-Aware Routing），支援 2 台以上 Mac Studio 無縫橫向擴充。
