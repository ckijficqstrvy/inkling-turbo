# Inkling-Turbo

[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20macOS%2014%2B-black.svg)](#硬體支援矩陣)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB.svg)](pyproject.toml)

專為 **Apple Silicon 統一記憶體架構** 與 **Inkling-2-Mini（`inkling2_loop`：26.4B-A3.4B 循環式稀疏 MoE）** 從第一性原理打造的極速 Metal/MLX 推論引擎、雙語混合 2/3-bit 量化管線、台灣繁體中文無損投機解碼、**256K 高併發多人服務系統**與原生 SwiftUI macOS 控制台。

> [!TIP]
> **核心實測亮點（`v0.2.0+` · Apple M5 24 GB · macOS 27.3 · Metal 4 MPP · MLX 0.32.5）**
> - **全自動混合引擎（分組 2/3-bit `VPT=8` ＋ NAX MoE 門檻校準 ＋ `multi_user` 低併發 Draft v4 ＋ 雙通道 `k8v4` 稀疏 KV）**：`multi_user` 單人實測 **`63.84 tok/s`**（**Python `85.01 tok/s`**、繁中 `45.46 tok/s`、JSON `61.07 tok/s`，Peak **`11.68 GiB`**），多人接入無縫切入連續批次（`B=4` 解碼 **`+5.9%`** 達 `114.1 agg tok/s`；短中提示詞 Prefill **`+66%～+229%`**）；Route 3A `mix18`（`8.94 GiB`）於 30 題評測達 **`28/30`（93.3%，台灣繁中 `4/4` 零簡體字、寫碼 `6/6`、數學 `6/6`、長文 `4/4`）** 且 10 題 **`10/10`**；雙通道 A+B 稀疏選頁零額外記憶體將 32K 真實多樣文本 KL 散度大降 **4.76×**（`0.2006 → 0.0421`）。
> - **256K 端到端極速三部曲（NAX 全域 Prefill ＋ 雙通道稀疏分頁驗證 ＋ 24 GiB 多對話 SSD 快取）**：Metal 4 NAX 全域 Prefill 於 128K／250K 分別快 **`5.68×`／`4.45×`**（`248.1`／`154.6 p/s`，Peak `15.25 GiB`）；雙通道稀疏分頁驗證（`L≤16`）＋不限長 DFlash 2（`draft_max_ctx=0`）將 256K `L=8` 驗證加速 **`7.93×`**（`601.9 → 75.90 ms`，Peak `12.95 GiB`）；預設開啟 `24 GiB` 多對話 SSD 尾端快照（相容 `INT8` SWA、`min_offload=1024`），256K `A→B→A` 切回命中 **`99.99%`**（`7.95 s` TTFT）。
> - **三層零介入智慧自動調度（預設 `default_reasoning_effort=auto`）**：
>   1. **1-Token 模型語義自評（[`self_router.py`](src/inkling_turbo/self_router.py)）**：零額外顯存 5 檔（`none/low/medium/high/xhigh`）自評＋`50 MiB` 無損 FP16 前綴快取（`~123–185 ms`，快取命中 `0.01 ms`），8 大領域 24 題全新盲測 **`24/24`（100%）@ `75.1 tok/s`**（20 題無咒語盲測 **`18/20` vs Regex `5/20`**）。
>   2. **動態三段 MoE 核心精度（`k4 → k5 → k6`）**：免重啟、零額外顯存依單題自動切換（一般題 `K=4` 極速、`high` 升 `K=5`、`xhigh/max` 升原生無損 `K=6`）。
>   3. **零關鍵字即時不確定度兜底（[`uncertainty.py`](src/inkling_turbo/uncertainty.py)）**：每步以目標 Logit 信心度（`~0.03 ms`）偵測模型持續猶豫並於生成中途自動補升 `K`（簡單題誤觸率 `0%`）。
> - **三方同機對照（vs `FermionResearch/Neutrino-2`）**：30 題精度 **`28/30` 平手**、全任務平均解碼快 **`+9.6%`**（繁中／JSON／寫碼快 **`+14%～+35%`**）、長文 Prefill 快近 **2 倍**（`662–707` vs `356–429 tok/s`），且具備 **256K 上下文、多人連續批次閘道與 100% Apache-2.0 授權**。
> - **全新原生 macOS 14+ SwiftUI 控制台（`v0.2.0`）**：統一 Obsidian/Pearl 設計系統、無邊框視窗、**`⌘K` 指令面板**、一鍵硬體全自動調校、每則回覆即時顯示 **`GPU K=4/5/6`** 與中途升檔徽章、三環即時遙測儀表板與 2×2 一鍵客戶端串接。

---

## 文件索引（三語完整對照）

| 文件 | 繁體中文 | English | 简体中文 |
|---|---|---|---|
| **完整技術論文** | [`docs/zh-TW/PAPER_INKLING_TURBO_2026.md`](docs/zh-TW/PAPER_INKLING_TURBO_2026.md) | [`docs/en/PAPER_INKLING_TURBO_2026.md`](docs/en/PAPER_INKLING_TURBO_2026.md) | [`docs/zh-CN/PAPER_INKLING_TURBO_2026.md`](docs/zh-CN/PAPER_INKLING_TURBO_2026.md) |
| **專案進度與里程碑總帳** | [`docs/zh-TW/PROGRESS_LEDGER.md`](docs/zh-TW/PROGRESS_LEDGER.md) | [`docs/en/PROGRESS_LEDGER.md`](docs/en/PROGRESS_LEDGER.md) | [`docs/zh-CN/PROGRESS_LEDGER.md`](docs/zh-CN/PROGRESS_LEDGER.md) |
| **里程碑 1（多人引擎 + Draft v4）** | [`docs/zh-TW/MILESTONE_20261226.md`](docs/zh-TW/MILESTONE_20261226.md) | [`docs/en/MILESTONE_20261226.md`](docs/en/MILESTONE_20261226.md) | [`docs/zh-CN/MILESTONE_20261226.md`](docs/zh-CN/MILESTONE_20261226.md) |
| **里程碑 2（Route 3A `mix18` + `VPT=8`）** | [`docs/zh-TW/MILESTONE_20261226_ROUTE3A.md`](docs/zh-TW/MILESTONE_20261226_ROUTE3A.md) | [`docs/en/MILESTONE_20261226_ROUTE3A.md`](docs/en/MILESTONE_20261226_ROUTE3A.md) | [`docs/zh-CN/MILESTONE_20261226_ROUTE3A.md`](docs/zh-CN/MILESTONE_20261226_ROUTE3A.md) |
| **三方同機對照（vs Neutrino-2）** | [`docs/zh-TW/COMPARISON_3WAY_20261226.md`](docs/zh-TW/COMPARISON_3WAY_20261226.md) | [`docs/en/COMPARISON_3WAY_20261226.md`](docs/en/COMPARISON_3WAY_20261226.md) | [`docs/zh-CN/COMPARISON_3WAY_20261226.md`](docs/zh-CN/COMPARISON_3WAY_20261226.md) |
| **多人併發甜蜜點與硬體配比指南** | [`docs/zh-TW/MULTI_USER_SIZING_20261226.md`](docs/zh-TW/MULTI_USER_SIZING_20261226.md) | [`docs/en/MULTI_USER_SIZING_20261226.md`](docs/en/MULTI_USER_SIZING_20261226.md) | [`docs/zh-CN/MULTI_USER_SIZING_20261226.md`](docs/zh-CN/MULTI_USER_SIZING_20261226.md) |
| **衍生權重 Model Card 草稿** | [`docs/release/README.md`](docs/release/README.md) | 含英文主文 | 含繁中／簡中摘要 |

---

## 模型範圍與已知限制

- **主力模型與多模型後端（`v0.2.0`）**：Inkling-Turbo 核心專為 **`thinkingmachines/Inkling-2-Mini`（`inkling2_loop`）** 深度最佳化（48 邏輯層、128 路由專家、40 次 SWA + 8 次全域注意力），並透過可擴充 [`ModelBackend`](src/inkling_turbo/backends/) 抽象層原生支援 **`Qwen3-MoE`**（`<think>` 通道解析）與 **`gpt-oss`**（Harmony 通道解析）。
- **已知限制**：
  1. **MLX 內部標頭依賴**：客製 NAX Metal 核已具備啟動自動探測（`probe_nax_headers()`）與無縫降級機制，但未來 MLX 大版本升級時仍可能需同步微調 NAX 綁定。
  2. **Tree 樹狀投機驗證預設關閉（選用）**：`L≤8` 分支樹驗證雖於繁中/難題拉高 `τ` `+10%～19%` 且 FP16 等價，但未融合樹狀注意力於 M5 上比融合線性核慢約 12%，故預設維持最快融合線性 Draft v4。
  3. **單調升級 Prefill 成本**：因 `chat_template.jinja` 將 `Thinking effort level:` 置於首則非系統訊息前，對話中途升級思考層級時當輪需重算一次 Prefill（已加入短追問遲滯保護減少不必要重算）。

---

## 硬體支援矩陣

| 平台 | 支援狀態 | 執行路徑 | 備註 |
|---|---|---|---|
| **Apple M5（24 GB+ 統一記憶體）** | **完整實測驗證** | Metal 4 MPP / NAX 滿血核（`band_attention_nax`、`moe_nax`、`VPT=8` 2-bit、FWHT-128 `k8v4`） | macOS 27.3、MLX 0.32.5、`153 GB/s` 實測 |
| **Apple M1 / M2 / M3 / M4** | **理論支援自動退回（未於實機驗證）** | 透過 `nax_available()` 自動退回 `scaled_dot_product_attention`、原生 `gather_qmm` 與非 NAX 解碼路徑 | 歡迎社群透過 GitHub Issues 回報實測結果 |
| **Intel Mac / Linux / Windows** | **不支援推論引擎** | 僅支援無 GPU 的純 Python 元件（閘道、路由器、安全邊界、設定測試） | GitHub Actions CPU CI 已驗證 |

---

## 系統架構

```mermaid
flowchart TD
    Clients["OpenAI / Anthropic / Ollama 相容客戶端（含 Magpie / Cline / Cursor / Claude Code / Open WebUI）"] --> GW["AsyncGateway（零 MLX · 多協定 · 斷線零殭屍取消）"]
    GW --> Mode{"主服務模式切換"}

    Mode -->|"solo_turbo (單人極速)"| Solo["Solo Turbo 路徑"]
    Solo --> Draft["DFlash 2 Draft v4（4-bit QAT + 64K 雙語短表）"]
    Solo --> PLookup["零運算 4→3→2-gram Prompt Lookup"]
    Solo --> Fallback["Roofline EWMA 自適應單 token 回退"]
    Draft --> Verify["48 層目標驗證（L≤8 · 零尾數 VPT=8 2-bit / NAX 3-bit）"]
    PLookup --> Verify
    Verify --> Rollback["O(1) 四狀態原子回滾（Ring SWA / Global / sconv / attn_res）"]

    Mode -->|"multi_user (256K 多人)"| Sched["單 GPU 連續批次排程器 + Chunked Prefill"]
    Sched --> Radix["64-tok Radix Prefix Tree（0-Copy 引用計數 + 邊界/尾端快照）"]
    Sched --> Pool["HybridPagedKVPool：40× SWA 環形 + 8× Global FWHT-128 k8v4 + 雙通道 Quest 4K"]
    Pool --> PagedFwd["批次化 forward_paged（Metal 4 NAX band_attention_nax + k6_core4）"]
    Pool -.->|"選配非同步 L2"| SSD["SSD Safetensors 冷前綴卸載"]
```

控制面（原生 SwiftUI 控制台 App ＋ 零 MLX Python 守護程式 `:18088` ＋ 多協定閘道 `:11435`）與 MLX / Metal 推論行程物理隔離；關閉引擎即結束子行程並 100% 歸還統一記憶體。

---

## 實測數據（Apple M5 24 GB）

### 1. 演進與三方同機對照（vs 獨立隔離對照 `FermionResearch/Neutrino-2`）

| 設定 | 權重體積 | 10 題標準 | 30 題進階 | 繁中嚴格 (`Z01–Z04`) | 30 題均速 | Non-Think 4 場景 | Prefill (2K–23K) | 授權 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 上游 Strata `0.1.72`（無草稿） | ~11.7 GiB | Baseline | — | — | ~32.7 tok/s | 32.7 tok/s | 478 p/s | — |
| 里程碑 1：舊 `3-bit` + `k5_core3` + Draft v4 | 11.08 GiB | **10/10** | 24/30 (80.0%) | 2/4（滲 4 簡體字） | **62.59 tok/s** | **58.00 tok/s** | ~700–1,000 p/s | Apache-2.0 |
| **Route 3A `mix18` + `k6_core5`（10/10 備選）** | **8.94 GiB** | **10/10** | 27/30 (90.0%) | **4/4（0 簡體）** | 53.17 tok/s | 55.32 tok/s | **662–707+ p/s** | Apache-2.0 |
| **Route 3A `mix18` + `k6_core4`（現役預設）** | **8.94 GiB** | 9/10 | **28/30 (93.3%)** | **4/4（0 簡體）** | **59.99 tok/s** | **56.19 tok/s** | **662–707+ p/s** | Apache-2.0 |
| 隔離對照 `FermionResearch/Neutrino-2` + Draft v4 | 4.84 GB (RSS 5.26 GiB) | 10/10 | **28/30 (93.3%)** | 4/4（0 簡體） | 54.74 tok/s | 48.18 tok/s | 356–429 p/s | Fermion 1.1 |

> *合規聲明*：`FermionResearch/Neutrino-2` 僅在完全隔離環境透過官方 `fermion serve` 做數值對照，未將任何權重、輸出或程式碼接入訓練／蒸餾／推論管線。詳見 [`NOTICE`](NOTICE) 與 [`docs/zh-TW/COMPARISON_3WAY_20261226.md`](docs/zh-TW/COMPARISON_3WAY_20261226.md)。

### 2. 思考速度 vs. 回覆出字速度實測（`mix18` + Draft v4 + 64K 短表 + 雙通道 `k8v4`）

`Inkling-2-Mini` 思考通道（`<|content_thinking|>`）以英文進行，切換至回覆通道（`<|content_text|>`）後改以對話語言出字：

| 情境 | 等級 / `K_core` | Prompt | 思考速度（英文） | 回覆出字速度 | 回覆字元/秒 | 整題總均速 (`τ`) |
|---|---|---:|---:|---:|---:|---:|
| 繁中邏輯推理 | `low` / `medium` (`K=4`) | 79 tok | **`47.3–49.6 tok/s`** | **`41.3–44.4 tok/s`** | `43.5–48.9 字/秒` | `45.2–46.5 tok/s` (`2.65–2.82`) |
| 數學證明（繁中） | `high` (`K=5`) | 76 tok | **`56.2 tok/s`** | **`42.2 tok/s`** | `62.2 字/秒` | `50.8 tok/s` (`3.39`) |
| Python 演算法＋繁中 | `low` (`K=4`) | 55 tok | **`77.1 tok/s`** | **`70.9 tok/s`** | `178.4 字元/秒` | `74.7 tok/s` (`4.83`) |
| 直出回覆（繁中／Python） | `none` (`K=4`) | 38–50 tok | — | **`46.9` / `67.1 tok/s`** | `62.6` / `211.2 /秒` | `46.9` / `67.2 tok/s` (`2.11` / `4.23`) |
| 12K 長文思考 | `low` (`K=4`，Dual-AB) | 11,564 tok | **`36.1 tok/s`** | — | — | `36.2 tok/s` (`2.82`) |

### 3. 多人併發甜蜜點與硬體配比（`k6_core4`，每位 256K 僅 `3.35 GiB`）

| 硬體規格 | 建議 `max_batch` | 一般辦公錯開（全 256K） | 一般辦公錯開（中短文 2K–16K） | 15 人錯開全 256K 實測／推演 |
|---|---:|---:|---:|---|
| **Apple M5 24 GB**（實測 `153 GB/s`） | `4` | **6 人**（宜 ≤32K，`13 tok/s`） | **6–8 人**（`15–19 tok/s`，TTFT `0.5s`） | 排隊偏久（建議 6–8 人內） |
| **M5 Max 128 GB**（`546–614 GB/s`） | `4` | **12–13 人**（`42–49 tok/s`） | **15–16 人**（`48–57 tok/s`） | `36–43 tok/s`，`p95=3.0–3.8s` |
| **M5 Ultra 96 GB**（`819+ GB/s`） | `6` | **14–16 人**（RAM 封頂 17 人） | **15–17 人** | `62+ tok/s`，但 Radix 快取空間較緊 |
| **M5 Ultra 256 GB**（`819–1,092 GB/s`） | `6` | **23–31 人**（`44–57 tok/s`） | **28–39 人**（`53–64 tok/s`） | **`62–92 tok/s`，`TTFT p95 ≤ 0.16s` + `125 GiB` 快取** |

原始數據檔案保留於 [`benchmarks/results/`](benchmarks/results/)。

---

## 快速開始

> [!IMPORTANT]
> 本專案**不包含**模型權重檔（`.safetensors`、`models/`、`data/`）。預設透過 `huggingface_hub` 自動下載 Apache-2.0 上游倉庫（`VisualInference/Inkling-2-Mini-MLX-3bit` 與 `incoai/Inkling-2-Mini-DFlash2`）；Route 3A `mix18` 與 Draft v4 的本地 Model Card 草稿請見 [`docs/release/`](docs/release/)。

### 1. 環境安裝（Apple Silicon macOS + `uv`）

```bash
git clone https://github.com/ckijficqstrvy/inkling-turbo.git
cd inkling-turbo
uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
```

參數優先序：**CLI 參數 > Shell 環境變數（`INKLING_*`）> `.env` 檔案 > 內建預設值**。
透過 `INKLING_AGENT_LANGUAGE=auto|en|zh-TW|zh-CN` 設定 Agent 預設回覆語系（預設 `auto`，跟隨使用者輸入語言）。
透過 `INKLING_LOCKED_PATHS` 或 `config/safety.json` 自行擴充 macOS 安全邊界鎖定目錄。

### 2. 硬體檢查與 CLI 執行

```bash
.venv/bin/inkling-turbo info

.venv/bin/inkling-turbo chat \
  --prompt "請用繁體中文條列說明 Apple Silicon 統一記憶體對 MoE 推論頻寬的優勢。" \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 6 --moe-core-k 4 \
  --temp 0.6 --max-tokens 256

.venv/bin/inkling-turbo bench --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
.venv/bin/inkling-turbo eval  --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
```

### 3. 編譯與啟動原生 SwiftUI macOS 控制台

需求：Xcode Command Line Tools（`xcode-select --install`）與 macOS 14+：

```bash
./scripts/build_macos_app.sh
open "Inkling Turbo Console.app"
```

無頭伺服器模式：

```bash
.venv/bin/inkling-turbo serve --control-port 18088
```

- **分層漸進式設定頁**：`引擎與掛載設定`（三層：常用開關 → 摺疊主題區附摘要徽章 → 進階專家區）與 `對外閘道設定`（兩層），兼顧新手易用與專家完整控制。
- **即時三語切換**：側欄底部支援 `System` / `English` / `繁體中文` / `简体中文` 切換並持久化偏好。
- **多協定閘道（`:11435`）**：支援 OpenAI 相容（含 Magpie / Cline / Cursor / Open WebUI）、Anthropic（`/v1/messages`）、Ollama（`/api/*`）、`/props`、`/health` 與 Prometheus `/metrics`。

---

## 測試與驗證

```bash
# 無 GPU / 零權重純 Python 單元測試
.venv/bin/pytest tests/test_env_config.py tests/test_effort_router.py tests/test_agent_workbench.py tests/test_server_gateway.py -q

# 完整測試套件（Apple Silicon + MLX）
.venv/bin/pytest tests/ -q

# macOS 控制台 Release 編譯
cd app/InklingTurboConsole && swift build -c release
```

---

## 授權與致謝

本專案以 **Apache License 2.0** 釋出，詳見 [`LICENSE`](LICENSE) 與 [`NOTICE`](NOTICE)。
感謝 **Thinking Machines Lab**（`thinkingmachines/Inkling-2-Mini`，Apache-2.0）、**incoai**（`incoai/Inkling-2-Mini-DFlash2`，Apache-2.0）、**oMLX** v0.8.5（`jundot/oMLX`，Apache-2.0）與 **Strata**（FWHT-128 `k8v4` 設計靈感）。
