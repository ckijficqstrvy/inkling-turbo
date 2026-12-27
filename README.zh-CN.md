# Inkling-Turbo

[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20macOS%2014%2B-black.svg)](#硬件支持矩阵)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB.svg)](pyproject.toml)

专为 **Apple Silicon 统一内存架构** 与 **Inkling-2-Mini（`inkling2_loop`：26.4B-A3.4B 循环式稀疏 MoE）** 从第一性原理打造的极速 Metal/MLX 推理引擎、双语混合 2/3-bit 量化管线、繁体中文无损投机解码、**256K 高并发多人服务系统**与原生 SwiftUI macOS 控制台。

> [!TIP]
> **核心实测亮点（Apple M5 24 GB · macOS 27.3 · Metal 4 MPP · MLX 0.32.5）**
> - **Route 3A `mix18`（`8.94 GiB`）＋ 零尾数 `uint16_t` `VPT=8` 2-bit Metal 核 ＋ Stage 2 Draft v4（4-bit QAT + 64K 双语短表）**：默认推荐 **`k6_core4`** 在 30 题进阶评测达到 **`28/30`（93.3%，台湾繁中 `4/4` 零简体字、编程 `6/6`、数学 `6/6`、长文本 `4/4`）@ `59.99 tok/s`**（可选 `k6_core5` 达到标准 `10/10`＋进阶 `27/30` @ `53.17 tok/s`，两者 40 题合计同为 `37/40`）。
> - **自动难度思考路由（Route A）**：零 MLX 依赖的 [`effort_router.py`](src/inkling_turbo/effort_router.py) 支持英／繁中／简中信号分派 `none` / `low` / `medium` / `high`（工具模式保底 `low`、连续失败升级、单调 SHA-256 LRU `StickyEffortCache` 保护 Prefix KV 缓存）；日常短对话 6 题实测 **`1.63×` 加速**（`16.95s → 10.39s`，省 **54% tokens**）。
> - **三方同机对照（vs `FermionResearch/Neutrino-2`）**：30 题精度 **`28/30` 打平**、全任务平均解码快 **`+9.6%`**（繁中／JSON／编程快 **`+14%～+35%`**）、长文本 Prefill 快近 **2 倍**（`662–707` vs `356–429 tok/s`），且具备 **256K 上下文、多人连续批处理网关与 100% Apache-2.0 无限制许可**。
> - **256K 高并发多人服务**：Hybrid Paged KV 池（SWA 1024 + FWHT-128 `k8v4` + Quest 4K 稀疏注意力，**每位 256K 活跃用户仅占 `3.35 GiB`**）＋ 64-tok 0-Copy Radix Prefix Tree。单台 M5 24 GB 实测通过 **20 人并发（40/40 `200 OK`、Peak `12.84 GiB` 零 OOM）**，错峰甜点 **6–8 人**（校准推演：M5 Max 128 GB **12–15 人**、M5 Ultra 256 GB **20–30 人 @ 44–92 tok/s**）。

---

## 文档索引（三语完整对照）

| 文档 | 简体中文 | English | 繁體中文 |
|---|---|---|---|
| **完整技术论文** | [`docs/zh-CN/PAPER_INKLING_TURBO_2026.md`](docs/zh-CN/PAPER_INKLING_TURBO_2026.md) | [`docs/en/PAPER_INKLING_TURBO_2026.md`](docs/en/PAPER_INKLING_TURBO_2026.md) | [`docs/zh-TW/PAPER_INKLING_TURBO_2026.md`](docs/zh-TW/PAPER_INKLING_TURBO_2026.md) |
| **项目进度与里程碑总账** | [`docs/zh-CN/PROGRESS_LEDGER.md`](docs/zh-CN/PROGRESS_LEDGER.md) | [`docs/en/PROGRESS_LEDGER.md`](docs/en/PROGRESS_LEDGER.md) | [`docs/zh-TW/PROGRESS_LEDGER.md`](docs/zh-TW/PROGRESS_LEDGER.md) |
| **里程碑 1（多人引擎 + Draft v4）** | [`docs/zh-CN/MILESTONE_20261226.md`](docs/zh-CN/MILESTONE_20261226.md) | [`docs/en/MILESTONE_20261226.md`](docs/en/MILESTONE_20261226.md) | [`docs/zh-TW/MILESTONE_20261226.md`](docs/zh-TW/MILESTONE_20261226.md) |
| **里程碑 2（Route 3A `mix18` + `VPT=8`）** | [`docs/zh-CN/MILESTONE_20261226_ROUTE3A.md`](docs/zh-CN/MILESTONE_20261226_ROUTE3A.md) | [`docs/en/MILESTONE_20261226_ROUTE3A.md`](docs/en/MILESTONE_20261226_ROUTE3A.md) | [`docs/zh-TW/MILESTONE_20261226_ROUTE3A.md`](docs/zh-TW/MILESTONE_20261226_ROUTE3A.md) |
| **三方同机对照（vs Neutrino-2）** | [`docs/zh-CN/COMPARISON_3WAY_20261226.md`](docs/zh-CN/COMPARISON_3WAY_20261226.md) | [`docs/en/COMPARISON_3WAY_20261226.md`](docs/en/COMPARISON_3WAY_20261226.md) | [`docs/zh-TW/COMPARISON_3WAY_20261226.md`](docs/zh-TW/COMPARISON_3WAY_20261226.md) |
| **多人并发甜点与硬件配比指南** | [`docs/zh-CN/MULTI_USER_SIZING_20261226.md`](docs/zh-CN/MULTI_USER_SIZING_20261226.md) | [`docs/en/MULTI_USER_SIZING_20261226.md`](docs/en/MULTI_USER_SIZING_20261226.md) | [`docs/zh-TW/MULTI_USER_SIZING_20261226.md`](docs/zh-TW/MULTI_USER_SIZING_20261226.md) |
| **衍生权重 Model Card 草稿** | [`docs/release/README.md`](docs/release/README.md) | 含英文主文 | 含繁中／简中摘要 |

---

## 模型范围与已知限制

- **专精模型范围**：Inkling-Turbo 专为 **`thinkingmachines/Inkling-2-Mini`（`inkling2_loop`）** 设计（实体 24 层展开为 48 逻辑层访问：6 Prelude + 12 × 3 循环核心 + 6 Coda，128 路由专家，40 次 SWA `W=1024` + 8 次全局注意力），**并非**通用多模型推理引擎。
- **已知限制**：
  1. **MLX 内部头文件依赖**：定制 NAX Metal 核引用了 MLX 内部头文件（如 `steel/gemm/nax.h`），未来 MLX 大版本升级时可能需要同步调整。
  2. **尚未实现 `B=6..16` Grouped GEMM**：多人模式目前仍采用逐对 `gather_qmv`，尚未将多位用户路由至同一专家的权重合并读取；这是 M5 Max / Ultra 回报最高的下一步优化项。
  3. **启发式 Auto Effort Router**：[`effort_router.py`](src/inkling_turbo/effort_router.py) 目前使用规则式判断，少数语义边界题目可能误判；控制台每条回复下方均展示思考等级胶囊标签以便观察。
  4. **单调升级 Prefill 开销**：因 `chat_template.jinja` 将 `Thinking effort level:` 置于首条非系统消息前，对话中途往上升级时当轮需重算一次 Prefill。

---

## 硬件支持矩阵

| 平台 | 支持状态 | 执行路径 | 备注 |
|---|---|---|---|
| **Apple M5（24 GB+ 统一内存）** | **完整实测验证** | Metal 4 MPP / NAX 满血核（`band_attention_nax`、`moe_nax`、`VPT=8` 2-bit、FWHT-128 `k8v4`） | macOS 27.3、MLX 0.32.5、`153 GB/s` 实测 |
| **Apple M1 / M2 / M3 / M4** | **理论支持自动回退（未在真机验证）** | 通过 `nax_available()` 自动回退 `scaled_dot_product_attention`、原生 `gather_qmm` 与非 NAX 解码路径 | 欢迎社区通过 GitHub Issues 反馈实测结果 |
| **Intel Mac / Linux / Windows** | **不支持推理引擎** | 仅支持无 GPU 的纯 Python 组件（网关、路由器、安全边界、配置测试） | GitHub Actions CPU CI 已验证 |

---

## 系统架构

```mermaid
flowchart TD
    Clients["OpenAI / Anthropic / Ollama 兼容客户端（含 Magpie / Cline / Cursor / Claude Code / Open WebUI）"] --> GW["AsyncGateway（零 MLX · 多协议 · 断线零僵尸取消）"]
    GW --> Mode{"主服务模式开关"}

    Mode -->|"solo_turbo (单人极速)"| Solo["Solo Turbo 路径"]
    Solo --> Draft["DFlash 2 Draft v4（4-bit QAT + 64K 双语短表）"]
    Solo --> PLookup["零计算 4→3→2-gram Prompt Lookup"]
    Solo --> Fallback["Roofline EWMA 自适应单 token 回退"]
    Draft --> Verify["48 层目标验证（L≤8 · 零尾数 VPT=8 2-bit / NAX 3-bit）"]
    PLookup --> Verify
    Verify --> Rollback["O(1) 四状态原子回滚（Ring SWA / Global / sconv / attn_res）"]

    Mode -->|"multi_user (256K 多人)"| Sched["单 GPU 连续批处理调度器 + Chunked Prefill"]
    Sched --> Radix["64-tok Radix Prefix Tree（0-Copy 引用计数 + 边界/尾端快照）"]
    Sched --> Pool["HybridPagedKVPool：40× SWA 环形 + 8× Global FWHT-128 k8v4 + Quest 4K"]
    Pool --> PagedFwd["批处理 forward_paged（Metal 4 NAX band_attention_nax + k6_core4）"]
    Pool -.->|"可选异步 L2"| SSD["SSD Safetensors 冷前缀卸载"]
```

控制面（原生 SwiftUI 控制台 App ＋ 零 MLX Python 守护进程 `:18088` ＋ 多协议网关 `:11435`）与 MLX / Metal 推理进程物理隔离；关闭引擎即终止子进程并 100% 归还统一内存。

---

## 实测数据（Apple M5 24 GB）

### 1. 演进与三方同机对照（vs 独立隔离对照 `FermionResearch/Neutrino-2`）

| 配置 | 权重体积 | 10 题标准 | 30 题进阶 | 台湾繁中严格 (`Z01–Z04`) | 30 题均速 | Non-Think 4 场景 | Prefill (2K–23K) | 许可 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 上游 Strata `0.1.72`（无草稿） | ~11.7 GiB | Baseline | — | — | ~32.7 tok/s | 32.7 tok/s | 478 p/s | — |
| 里程碑 1：旧 `3-bit` + `k5_core3` + Draft v4 | 11.08 GiB | **10/10** | 24/30 (80.0%) | 2/4（渗 4 简体字） | **62.59 tok/s** | **58.00 tok/s** | ~700–1,000 p/s | Apache-2.0 |
| **Route 3A `mix18` + `k6_core5`（10/10 备选）** | **8.94 GiB** | **10/10** | 27/30 (90.0%) | **4/4（0 简体）** | 53.17 tok/s | 55.32 tok/s | **662–707+ p/s** | Apache-2.0 |
| **Route 3A `mix18` + `k6_core4`（默认推荐）** | **8.94 GiB** | 9/10 | **28/30 (93.3%)** | **4/4（0 简体）** | **59.99 tok/s** | **56.19 tok/s** | **662–707+ p/s** | Apache-2.0 |
| 隔离对照 `FermionResearch/Neutrino-2` + Draft v4 | 4.84 GB (RSS 5.26 GiB) | 10/10 | **28/30 (93.3%)** | 4/4（0 简体） | 54.74 tok/s | 48.18 tok/s | 356–429 p/s | Fermion 1.1 |

> *合规声明*：`FermionResearch/Neutrino-2` 仅在完全隔离环境中通过官方 `fermion serve` 做数值对照，未将任何权重、输出或代码接入训练／蒸馏／推理管线。详见 [`NOTICE`](NOTICE) 与 [`docs/zh-CN/COMPARISON_3WAY_20261226.md`](docs/zh-CN/COMPARISON_3WAY_20261226.md)。

### 2. 多人并发甜点与硬件配比（`k6_core4`，每位 256K 仅 `3.35 GiB`）

| 硬件规格 | 建议 `max_batch` | 常规办公错峰（全 256K） | 常规办公错峰（中短文 2K–16K） | 15 人错峰全 256K 实测／推演 |
|---|---:|---:|---:|---|
| **Apple M5 24 GB**（实测 `153 GB/s`） | `4` | **6 人**（宜 ≤32K，`13 tok/s`） | **6–8 人**（`15–19 tok/s`，TTFT `0.5s`） | 排队偏久（建议 6–8 人内） |
| **M5 Max 128 GB**（`546–614 GB/s`） | `4` | **12–13 人**（`42–49 tok/s`） | **15–16 人**（`48–57 tok/s`） | `36–43 tok/s`，`p95=3.0–3.8s` |
| **M5 Ultra 96 GB**（`819+ GB/s`） | `6` | **14–16 人**（内存封顶 17 人） | **15–17 人** | `62+ tok/s`，但 Radix 缓存空间偏紧 |
| **M5 Ultra 256 GB**（`819–1,092 GB/s`） | `6` | **23–31 人**（`44–57 tok/s`） | **28–39 人**（`53–64 tok/s`） | **`62–92 tok/s`，`TTFT p95 ≤ 0.16s` + `125 GiB` 缓存** |

原始数据文件保留于 [`benchmarks/results/`](benchmarks/results/)。

---

## 快速开始

> [!IMPORTANT]
> 本项目**不包含**模型权重文件（`.safetensors`、`models/`、`data/`）。默认通过 `huggingface_hub` 自动下载 Apache-2.0 上游仓库（`VisualInference/Inkling-2-Mini-MLX-3bit` 与 `incoai/Inkling-2-Mini-DFlash2`）；Route 3A `mix18` 与 Draft v4 的本地 Model Card 草稿请见 [`docs/release/`](docs/release/)。

### 1. 环境安装（Apple Silicon macOS + `uv`）

```bash
git clone https://github.com/ckijficqstrvy/inkling-turbo.git
cd inkling-turbo
uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
```

参数优先级：**CLI 参数 > Shell 环境变量（`INKLING_*`）> `.env` 文件 > 内置默认值**。
通过 `INKLING_AGENT_LANGUAGE=auto|en|zh-TW|zh-CN` 设置 Agent 默认回复语言（默认 `auto`，跟随用户输入语言）。
通过 `INKLING_LOCKED_PATHS` 或 `config/safety.json` 自行扩展 macOS 安全边界锁定目录。

### 2. 硬件检查与 CLI 运行

```bash
.venv/bin/inkling-turbo info

.venv/bin/inkling-turbo chat \
  --prompt "请用简体中文条列说明 Apple Silicon 统一内存对 MoE 推理带宽的优势。" \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 6 --moe-core-k 4 \
  --temp 0.6 --max-tokens 256

.venv/bin/inkling-turbo bench --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
.venv/bin/inkling-turbo eval  --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
```

### 3. 编译与启动原生 SwiftUI macOS 控制台

依赖：Xcode Command Line Tools（`xcode-select --install`）与 macOS 14+：

```bash
./scripts/build_macos_app.sh
open "Inkling Turbo Console.app"
```

无头服务器模式：

```bash
.venv/bin/inkling-turbo serve --control-port 18088
```

- **分层渐进式设置页**：`引擎与挂载设置`（三层：常用开关 → 折叠主题区附摘要徽章 → 高级专家区）与 `对外网关设置`（两层），兼顾新手易用与专家完整控制。
- **实时三语切换**：侧边栏底部支持 `System` / `English` / `繁體中文` / `简体中文` 切换并持久化偏好。
- **多协议网关（`:11435`）**：支持 OpenAI 兼容（含 Magpie / Cline / Cursor / Open WebUI）、Anthropic（`/v1/messages`）、Ollama（`/api/*`）、`/props`、`/health` 与 Prometheus `/metrics`。

---

## 测试与验证

```bash
# 无 GPU / 零权重纯 Python 单元测试
.venv/bin/pytest tests/test_env_config.py tests/test_effort_router.py tests/test_agent_workbench.py tests/test_server_gateway.py -q

# 完整测试套件（Apple Silicon + MLX）
.venv/bin/pytest tests/ -q

# macOS 控制台 Release 编译
cd app/InklingTurboConsole && swift build -c release
```

---

## 许可与致谢

本项目以 **Apache License 2.0** 开源，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
感谢 **Thinking Machines Lab**（`thinkingmachines/Inkling-2-Mini`，Apache-2.0）、**incoai**（`incoai/Inkling-2-Mini-DFlash2`，Apache-2.0）、**oMLX** v0.8.5（`jundot/oMLX`，Apache-2.0）与 **Strata**（FWHT-128 `k8v4` 设计灵感）。
