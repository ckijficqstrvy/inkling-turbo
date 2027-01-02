# Inkling-Turbo 專案進度與里程碑總帳（Progress Ledger）

[English](../en/PROGRESS_LEDGER.md) | **繁體中文** | [简体中文](../zh-CN/PROGRESS_LEDGER.md)

- **最後更新**：2027-01-02（`v0.2.0+` 256K 三部曲 ＋ MoE NAX/3-bit 分組校準 ＋ 多對話 SSD 快取）
- **倉庫分支**：`main`（`https://github.com/ckijficqstrvy/inkling-turbo.git`）
- **實測基準機**：Apple M5 24 GB Unified Memory（`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5）
- **目前狀態**：**量產就緒（`v0.2.0+` 全自動混合引擎 ＋ 256K NAX Prefill／稀疏驗證／24 GiB 多對話 SSD 快取 ＋ 三層智慧路由 ＋ 原生 SwiftUI 控制台）**

---

## 一、現行部署快照（Active Production State）

| 項目 | 現行配置／版本 | 驗證狀態 |
|---|---|---|
| **現役主模型** | `models/inkling2-mini-mlx-3a-mix18`（18 層 GPTQ+AWQ 2-bit + 6 核心敏感層 3-bit，`8.94 GiB`） | 預設 **`k6_core4`**（`9/10` + `28/30` @ `59.99 tok/s`）；可選 `k6_core5`（`10/10` + `27/30` @ `53.17 tok/s`），40 題平手 `37/40` |
| **現役草稿與短表** | `models/inkling2-dflash2-zhtw`（Draft v4，4-bit STE QAT，SHA256 `08008414905fb13d`）＋ `65,536` 雙語短表（`draft_max_ctx=0` 全 256K 啟用，驗證端完整 `200,058`） | `+6.63%` 勝 v3、`0.00%` 精度損耗（10 題 `10/10`）；英文思考 `47–77 tok/s`、繁中回覆 `41–47 tok/s`、Python `67–85 tok/s` |
| **稀疏全域 KV 與 256K** | FWHT-128 `k8v4` ＋ **雙通道（`A+B`）Quest 4K 解碼與稀疏驗證（`L≤16`）**＋ 256K NAX 全域 Prefill ＋ 自適應 SWA `INT8`（`3.35 GiB / 位 256K`） | 32K KL **-4.76×**；128K／250K Prefill 快 **`5.68×`／`4.45×`**（`248.1`／`154.6 p/s`）；256K `L=8` 驗證快 **`7.93×`**（`601.9 → 75.90 ms`） |
| **預設思考路由** | `default_reasoning_effort=auto`（1-Token 自評 [`self_router.py`](../../src/inkling_turbo/self_router.py)＋動態 `k4→k5→k6`＋[`uncertainty.py`](../../src/inkling_turbo/uncertainty.py)） | 8 領域 24 題 **`24/24`（100%）@ `75.1 tok/s`**；FP16 前綴快取 `50.2 MiB`（`123–185 ms`）；UI 即時顯示 `GPU K=4/5/6` 徽章 |
| **服務與多對話快取** | `solo_turbo`／`multi_user`（連續批次＋`B=1` Draft v4＋效益感知 Radix＋預設開啟 **`24 GiB` L2 SSD 多對話溢出**，`min_offload=1024`）＋ `Inkling Turbo Console.app` | `multi_user` 單人 **`63.84 tok/s`**；`B=4` 解碼 **`+5.9%`**（`114.1 agg tok/s`）；256K `A→B→A` 切回命中 **`99.99%`**（`7.95 s` TTFT） |
| **備份與回歸測試** | `models/VisualInference--Inkling-2-Mini-MLX-3bit`（`11.08 GiB`）· `.venv/bin/pytest tests/ -q` | **`280 passed, 2 skipped, 0 failed`** · 雲端 Colab：**0 台運行中**（累計約 `~7.1 / 100 CU`） |

---

## 二、核心里程碑總表

| 里程碑 | 關鍵標籤／提交 | 核心交付 | 代表性實測結果（M5 24 GB） | 狀態 |
|---|---|---|---|---|
| **1. Metal 4 底座與 DFlash 2** | Phase 0–5 | Ring SWA、4 狀態 O(1) 回滾、`d4h4`、DFlash 2 草稿＋Prompt Lookup＋Roofline EWMA、`oMLX` NAX／`moe_verify` 核 | JSON `122.15`、寫碼 `69.65`、9.6K Prefill `922.3 p/s`、`10/10` | **完成** |
| **2. 256K 分頁 KV 與多人引擎** | Phase 6–10 · `58d0cec` | FWHT-128 `k8v4` 分頁 KV、Quest 4K 稀疏解碼、`HybridPagedKVPool`、64-tok 0-Copy Radix、`AsyncGateway` 零殭屍斷線 | `3.35 GiB / 位 256K`、4-Agent TTFT **-46.6×**（`623 ms`）、`0` 殭屍 | **完成** |
| **3. 雙語 Draft v4 與 Route 3A** | `milestone-20261226-draft-v4` · `milestone-20261226-route3a` · `af79a01` | 64K 雙語短表＋4-bit QAT Draft v4；48 層 GPTQ+AWQ `mix18`（`8.94 GiB`）＋`VPT=8` 2-bit 核；隔離對照 `Neutrino-2`；併發配比掃描 | **`28/30`（93.3%，繁中 `4/4` 零簡體）**、勝 `Neutrino-2` 解碼 `+9.6%～35%`／Prefill `~2×`；M5 **6–8**、Max **12–15**、Ultra 256G **20–30 人** | **完成** |
| **4. 安全加固與合規** | `v0.1.1` | `:18088` `0600` Bearer Token（Python＋SwiftUI）、SSRF／CGNAT／IPv6 與 MCP 防護、`safety.py` 補漏、CORS 收斂、`0700` KV Offload、Vision 50MP 防護 | 安全／閘道 `22 passed`、Vision／Colab `7 passed` | **完成** |
| **5. 全自動混合引擎與新控制台** | `v0.2.0` | 分組 2-bit `VPT=8` 核、`multi_user` `B=1` Draft v4、三層智慧自評（1-Token 自評＋動態 `k4→k5→k6`＋`UncertaintyEscalator`）、自適應 SWA `INT8`、`ModelBackend`（`Inkling2`/`Qwen3-MoE`/`gpt-oss`）、全新 SwiftUI 控制台（`⌘K`、Autopilot） | 8 領域 **`24/24` @ `75.1 tok/s`**、`multi_user` 單人 **`63.84 tok/s`** | **完成** |
| **6. 雙通道稀疏 KV 升級** | `5c21886` | 單人與多人批次 Quest 4K 升級為雙通道 A（上界）＋B（盒中點質心），含異質批次防重複選頁（`-1e20 > -1e30`） | 32K KL **-4.76×**（`0.2006 → 0.0421`）、Top-1 `95.8%`、零額外記憶體、256K `32.43 tok/s`、`247 passed` | **完成** |
| **7. MoE 校準與 256K 三部曲** | `2027-01-02` | 分組 3-bit `VPT=8` 核＋M5 NAX `>=64` 門檻校準＋效益感知 Radix 淘汰；256K NAX 全域 Prefill（含逐層峰值保護與末 2047 token 草稿捕捉）；256K 雙通道稀疏分頁驗證（`L≤16`）＋`draft_max_ctx=0`；24 GiB 多對話 SSD 尾端快照（`INT8` 相容、`min_offload=1024`） | 短中 Prefill **`+66%～+229%`**、128K／250K Prefill **`5.68×`／`4.45×`**、256K `L=8` 驗證 **`7.93×`**、256K `A→B→A` 命中 **`99.99%`**、`10/10`、`280 passed` | **完成** |

---

## 三、關鍵架構決策紀錄（Decision Register）

1. **決策 D1 — 採納 Route 3A `mix18`，擱置 Route 3B（Trellis/QTIP）**：`mix18` 與 `Neutrino-2` 精度平手（`28/30`）、繁中／JSON／寫碼快 `+14%～+35%`，且原生 `affine 2/3-bit` 可走 Metal 4 NAX，使 Prefill 達 `662–707 tok/s`（非 NAX 查表核 `356–429 tok/s` 的近 **2 倍**）。
2. **決策 D2 — 鎖定同時解碼槽數（M5/Max `B=4`、Ultra `B=6`）＋ 預設 `k6_core4`**：`B=8` 會讓 128 專家聯集翻倍、單人腰斬（`12.7 → 6.4 tok/s`）；`k6_core4` 較 `k6_core5` 多 `+19%～+28.5%` 多人吞吐並維持 `28/30`。
3. **決策 D3 — 15 人 × 256K 採購首選 M5 Ultra 256 GB（而非 96 GB）**：15 人零共享需 `50.2 GiB` KV + `8.94 GiB` 權重；96 GB 幾乎塞滿 `~71 GiB` wired 上限，256 GB 則保留 `125 GiB` 給跨輪 Radix 快取（`62–92 tok/s`，`TTFT p95 ≤ 0.16s`）。
4. **決策 D4 — 預設啟用 `default_reasoning_effort=auto`（三層自評＋動態 `k4→k5→k6`）**：省下簡單題 54% 思考 token（日常 6 題快 `1.63×`），難題自動免重啟升檔至 `K=5/6` 並保護 Prefix KV 快取。
5. **決策 D5 — HorizonKV 評估、`Qwen4-35B-A3B` 換模與樹狀驗證取捨（2026-12-30）**：
   - **已採納**：零額外記憶體的雙通道 A+B 評分（`5c21886`）。
   - **留待需求觸發**：主動 NVMe 冷頁分頁（`pread + F_NOCACHE`）已於本機實測可行（1M GPU KV 自 `12.25 GiB → 536 MiB`、`23.4×`、預估 `ri=16` 達 `28.8 tok/s`），待真有 >256K 需求再做成選用開關。
   - **不採納**：(1) 不在本機 24 GB Mac 換用 `Qwen4-35B-A3B`（4/3-bit 超出 24 GB，唯一塞得進的 `2bit-24GB` 常駐 `13.6 GiB` 且無 DFlash2/MTP）；(2) 暫不寫 48 層 Fused Metal Tree Verify（在 `153 GB/s` M5 上繁中已達 `41–47 tok/s`／`44–63 字/秒`，維護成本遠高於 `+5–10%` 邊際加速）。
6. **決策 D6 — Basalt 借鑒評估與 256K 極速三部曲（2027-01-02）**：
   - **已採納（第一輪無損加速）**：新增 `gather_qmm_grouped_b3`（`m≤4` 3-bit `VPT=8` 專家分組核）、校準 M5 NAX MoE 門檻（`grouped_b2≥8`、`grouped_b3≥12`、`NAX≥64`，非 NAX 維持 `4×num_experts`）與效益感知 Radix 淘汰；短中提示詞 Prefill 快 **`+65.9%～+228.8%`**、多人 `B=4` 解碼快 **`+5.9%`**、零額外顯存且 10 題精度 **`10/10`**。
   - **已採納（第二輪 256K 三部曲）**：(1) `>=20 GB` 機型解鎖 256K Metal 4 NAX 全域 Prefill（搭配逐全域層 `mx.eval` 防止反量化緩衝堆疊，並將 Chunked Prefill 草稿捕捉收斂至最後 `2,047` token），實測 128K／250K Prefill 快 **`5.68×`／`4.45×`**（`248.1`／`154.6 p/s`，Peak `14.30`／`15.25 GiB`）；(2) 新增 `paged_verify_attention_k8v4_sparse_gated` 並將 `draft_max_ctx` 預設改為 `0`（不限長），256K `L=8` 驗證自 `601.9 ms` 降至 **`75.90 ms`（`7.93×`）**；(3) 借鑒 `Qwen4-35B-A3B-turbo`（`08a2cf3`）預設開啟 `24 GiB` SSD 多對話快取＋`min_offload=1024`＋非 64 對齊 `TerminalSnapshot`＋`INT8` SWA 可攜序列化＋優先比較 SSD 較長命中，實測 256K `A→B→A` 切回命中 **`99.99%`**（`7.95 s` TTFT）。
   - **已實測駁回**：(1) **`B=2..4` 多槽同時批次 DFlash 2 驗證**：於真實 `mix18 + Draft v4` 實測反比單 token 連續批次慢 **`-15.0%～-43.7%`**（128 專家聯集擴張＋逐槽草稿回滾開銷），已完整回退；(2) **同層按專家切分 2/3-bit 混合派發**：因雙 kernel 啟動與切分/拼接開銷，實測 `B=1` 單 token 慢 **`-14.2%`**、`B=2 L=8` 慢 **`-2.4%`**，於量化前即止損。

---

## 四、後續路線圖

1. **新機開箱 5 分鐘實測**：於 M5 Max 128 GB / M5 Ultra 256 GB 執行 `.venv/bin/python benchmarks/bench_sweet_spot.py`，驗證實機頻寬與 `hardware_profile.py` 自動預算。
2. **Metal 4 NAX 2-bit Grouped GEMM（`B=6..16`）**：合併跨槽同專家權重讀取，預估把單台 M5 Ultra 多人高批次吞吐再推高 **`+30%～+50%`**。
3. **選用 512K–1M 主動 NVMe 冷頁分頁（`--kv-nvme-paging`）**：若未來在 24 GB Mac 上出現 >256K 單人超長文剛需，直接基於已驗證的 `pread + F_NOCACHE` 雙通道原型落地。
4. **多機 Gateway 後端池**：團隊超過 25–30 人時於 `async_gateway.py` 加入前綴感知多節點路由（Prefix-Aware Routing），橫向擴充多台 Mac Studio。
