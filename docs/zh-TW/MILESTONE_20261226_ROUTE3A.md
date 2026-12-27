# Inkling-Turbo 里程碑 2 紀錄：方案 3A（雙語校準 GPTQ+AWQ 混合 2/3-bit + VPT=8 2-bit Metal 核）（2026-12-26）

[English](../en/MILESTONE_20261226_ROUTE3A.md) | **繁體中文** | [简体中文](../zh-CN/MILESTONE_20261226_ROUTE3A.md)


> **對照基準**：[docs/MILESTONE_20261226.md](MILESTONE_20261226.md)（標籤 `milestone-20261226-draft-v4`，`VisualInference 3-bit` `11.08 GiB` + `k5_core3` + Draft v4 + 64K 短表）
> **本次雲端成本**：Google Colab L4 單輪總耗約 **`~1.1 CU`**（已徹底 `delete_runtime`，確認 `0` 個執行中雲端節點），全程 100% 源自官方 Apache-2.0 `thinkingmachines/Inkling-2-Mini`。

---

## 一、關鍵技術突破

1. **48 層循環感知 Hessian 收集與雙語校準 GPTQ+AWQ 量化（`colab/quantize_route3a_gptq.py`）**：
   - 於 256 筆嚴格去污染雙語資料（40% 台灣繁中／思考鏈／Agent JSON、30% Python、20% 數學、10% 英文）收集全 24 層精準 `w13` `[2304, 2304]` Hessian（3 輪循環核心自動疊加 3 次訪問權重）＋ 3,072 顆專家各自獨立 `[1152, 1152]` `down_proj` Hessian；
   - 結合 **BF16 尺度感知群組最佳裁切（9 階 α 網格搜尋）＋ 8-專家批次 Cholesky GPTQ 誤差補償**，封裝為與 MLX `mx.quantize(..., bits=2, group_size=64, mode="affine")` **`0.0` 位元等價**的 `uint32` safetensors；
   - 驗證集 KL（對 NVFP4 原生教師）：普通 `2-bit RTN` 崩潰至 `KL=0.3936 / Top1=80.90%`，我們自研 `all24_2bit_gptq` 降至 **`KL=0.2028 / Top1=87.13%`**（誤差直接砍半！）。
   - **重要架構發現**：循環核心尾段 6 層（**`layers [10, 13, 14, 15, 16, 17]`**）因誤差跨 3 輪循環放大，`down_proj` 相對 MSE 最高（`0.076–0.090`），其餘 18 層（含外層 `0–5`、`18–23`）在 2-bit 極為穩健（`0.049–0.065`）→ 據此組裝出 **`mix18`（18 層 2-bit + 6 核心敏感層 3-bit，`8.94 GiB`）**。
2. **修補 Apple M5 2-bit 驗證 Metal 專核（`src/inkling_turbo/kernels/moe_verify.py`）**：
   - 發現原版 `moe_verify.py` 在 `bits=2` 時採 `VPT=16 (BLOCK=512)` 導致 `K=2304/1152` 尾段 50–75% SIMD 執行緒空轉且逐 byte 讀取，反比 3-bit 慢 25%；
   - 新增 **零尾數 `uint16_t` 向量化 `VPT=8 (BLOCK=256)` 2-bit Metal 核（`_b2_gs64_vpt8_kernel`）**，實測 M5 `M=8, k=8` 單層 `gate_up` 提速 **1.37×**（`1.207 → 0.879 ms`）、`down_proj` 提速 **1.66×**（`0.899 → 0.541 ms`），單次 48 層驗證省下 **`33 ms`**。

---

## 二、全面實測對照表（Apple M5 24 GB）

### 1. 單機精度 × 速度 × 記憶體 Pareto（全面掛載 Draft v4 + 64K 混合實證短表）

| 模型與專家設定 | 記憶體權重 | 10 題標準 | **30 題進階精度** | 繁中嚴格指令 (`Z01–Z04`) | 30 題均速 | 8 場景均速 |
|---|---:|---:|---:|---:|---:|---:|
| **里程碑 1：`3-bit` + `k5_core3`** | `11.08 GiB` | `10/10` | `24 / 30` (80.0%) | `2/4`（滲 4 簡體字） | `62.59 tok/s` | `57.26 tok/s` |
| Route 3A `all2bit` + `k8`（無剪枝） | **`8.23 GiB`** (`-2.85`) | `10/10` | `25 / 30` (83.3%) | **`4/4`（零簡體）** | `~42 tok/s` | — |
| Route 3A `all2bit` + `k6_core4` | **`8.23 GiB`** (`-2.85`) | — | `26 / 30` (86.7%) | **`4/4`（零簡體）** | `59.58 tok/s` | — |
| Route 3A `mix18` + `k8`（無剪枝） | `8.94 GiB` (`-2.14`) | `10/10` | `26–27 / 30` | **`4/4`（零簡體）** | `43.21 tok/s` | — |
| **Route 3A `mix18` + `k6_core5`（正式預設）** | **`8.94 GiB` (`-2.14`)** | **`10/10`** | **`27 / 30` (90.0%!)** | **`4/4`（零簡體）** | **`53.17 tok/s`** | `50.37 tok/s` (`code 92.3`) |
| **Route 3A `mix18` + `k6_core4`（極速高分檔）** | **`8.94 GiB` (`-2.14`)** | `9/10` | **`28 / 30` (93.3% 新高!)** | **`4/4`（零簡體）** | **`59.99 tok/s`** | `53.02 tok/s` (`τ=3.614`) |

> `mix18 + k6_core4` 在 30 題進階評測拿下 **`28/30`**（數學 `6/6`、寫碼 `6/6`、長上下文 `4/4`、繁中嚴格指令 `4/4` 零簡體字）；`mix18 + k6_core5` 達成 **`10/10`＋`27/30`** 零缺點平衡，預設寫入本機 `.env`。

### 2. 多人併發閘道引擎實測（Apple M5 24 GB：`multi_agent_after_*.json` vs `route3a_mix18_multi_*.json`）

| 多人壓測指標（`multi_user` 模式） | 里程碑 1（`3-bit` `11.08 GiB` + `k5_core3`） | **里程碑 2（`mix18` `8.94 GiB` + `k6_core5`）** | 變化 |
|---|---:|---:|---|
| **Metal 記憶體峰值（Peak）** | `14.546 GiB` | **`13.060 GiB`** | **`-1.49 GiB`（24G 釋出近 11 GiB！）** |
| **4-Agent `thundering_herd` 總耗時** | `12.36 s` | **`9.47 s`** | **`1.31×` 更快** |
| **4-Agent `thundering_herd` 總吞吐** | `25.89 tok/s` | **`33.16 tok/s`** | **`+28.1%`** |
| **4-Agent `thundering_herd` TTFT p50** | `7,507 ms` | **`4,408 ms`** | **`1.70×` 更低延遲** |
| **4-Agent `multi_turn` TTFT p50 / 完整性** | `1,083 ms` / `7/8` | **`986 ms` / `8/8` (100%)** | **破秒＋100% 完整** |
| **15-Agent `thundering_herd` 完整性 / TTFT p50** | `14/15` / `6,977 ms` | **`15/15` (100%) / `6,627 ms`** | **100% 完整、33,600 prefix 全命中** |
| **15-Agent `chaos` 斷線清理** | `13/13` 零殭屍 | **`13/13` (100%) 零殭屍** | 零殘留槽位／釘頁／錯誤 |

---

## 三、落點與下一步
- **現役主模型**：`models/inkling2-mini-mlx-3a-mix18`（`8.94 GiB`，原版 3-bit 完整保留於 `models/VisualInference--Inkling-2-Mini-MLX-3bit`）
- **接下來**：進入獨立隔離實測 `FermionResearch/Neutrino-2`（不介入本專案程式碼與訓練流程），於相同 8 場景＋10/30 題評測做三方橫向對照報告，作為後續評估「方案 3B（2.0–2.2 bpw Trellis/QTIP + Metal 4 查表核）」的精準參考。
