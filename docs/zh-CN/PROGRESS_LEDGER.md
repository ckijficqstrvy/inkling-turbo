# Inkling-Turbo 项目进度与里程碑总账（Progress Ledger）

[English](../en/PROGRESS_LEDGER.md) | [繁體中文](../zh-TW/PROGRESS_LEDGER.md) | **简体中文**

- **最后更新**：2026-12-30（`v0.2.0` 正式发布）
- **仓库分支**：`main`（`https://github.com/ckijficqstrvy/inkling-turbo.git`）
- **实测基准机**：Apple M5 24 GB 统一内存（`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5）
- **当前状态**：**生产就绪（`v0.2.0` Unified Auto-Turbo：Route 3A `mix18` + 分组 2-bit 核 + `multi_user` 低并发 Draft v4 + 1-Token 自评路由 + 动态 `k4→k5→k6` + 新版 SwiftUI 控制台）**

---

## 一、当前部署快照（Active Production State）

| 项目 | 当前配置／版本 | 验证状态 |
|---|---|---|
| **主力目标模型** | `models/inkling2-mini-mlx-3a-mix18`（18 层 GPTQ+AWQ 2-bit + 6 核心敏感层 3-bit，`8.94 GiB`） | 默认 **`k6_core4`**（`9/10` + `28/30` @ `59.99 tok/s`）；可选 `k6_core5`（`10/10` + `27/30` @ `53.17 tok/s`），40 题合计同为 `37/40` |
| **默认思考路由** | `default_reasoning_effort=auto`（1-Token 自评 [`self_router.py`](../../src/inkling_turbo/self_router.py)＋启发式备援＋[`uncertainty.py`](../../src/inkling_turbo/uncertainty.py) 中途升档） | 8 领域 24 题实测 **`24/24`（100%）@ `75.1 tok/s`**；精简 FP16 前缀缓存 `50.2 MiB`（`123–185 ms`）；UI 实时展示 `GPU K=4/5/6` 徽章 |
| **原版 3-bit 备份** | `models/VisualInference--Inkling-2-Mini-MLX-3bit`（`11.08 GiB`） | 完整保留供回归与对照 |
| **主力草稿模型** | `models/inkling2-dflash2-zhtw`（Stage 2 Draft v4，4-bit STE QAT，SHA256 `08008414905fb13d`） | `+6.63%` 温控 A/B 胜过 v3，Greedy 位等价 |
| **草稿词表短表** | `shortlist_empirical.npy`（`65,536` 混合实证双语短表，验证端仍为完整 200,058） | 0.00% 精度损失 |
| **服务双模式** | `solo_turbo`（单人极速＋Draft v4）／ `multi_user`（连续批处理＋Hybrid Paged KV＋Radix 0-Copy） | 集成于 `Inkling Turbo Console.app` |
| **自动化回归** | `.venv/bin/pytest tests/ -q` | **`246 passed, 2 skipped, 0 failed`** |
| **云端 Colab 账本** | **0 台运行中 Runtime**（已全部 `delete_runtime`） | 累计耗约 `~7.1 / 100 CU`（Draft v4 `~6.0` + 3A `~1.1`） |

---

## 二、全期阶段进度总表（Phase 0 → Final）

| 阶段 | 关键里程碑／Git 标签 | 核心交付 | 代表性实测结果（M5 24 GB） | 状态 |
|---|---|---|---|---|
| **Phase 0–1c** | MLX 底座 + Metal 4 融合核 + `d4h4` | 零拷贝 Ring SWA、4 状态 O(1) 回滚、MSL 融合核、`d4h4` 量化 | 繁中 `32.6 tok/s`、JSON `35.1 tok/s`、9.6K Prefill `556 p/s`、`10/10` | **完成** |
| **Phase 2–4B** | DFlash 2 块草稿 + `k5_core3` + 专核 | 6.5× Draft 选择器核、Prompt Lookup、Adaptive EWMA 回退 | 繁中 `41.4`、编程 `66.0`、数学 `74.5`、JSON `97.5 tok/s`、`10/10` | **完成** |
| **Phase 5** | 集成 `oMLX` 无损 NAX / Verify 核 | `moe_verify` L2 聚合、`moe_nax` + Softcapped SwiGLU、`chunk=2048` | JSON **`122.15`**、编程 `69.65`、9.6K Prefill **`922.3 p/s`**、`10/10` | **完成** |
| **Phase 6–10** | 256K `k8v4` + Quest 4K 稀疏注意力 | FWHT-128 `k8v4` 分页 KV、Quest 64-tok 页面 Top-K、防 36 GiB 缓存膨胀 | 256K 解码维持 `O(1)` 不降速、`3.35 GiB / 位 256K` | **完成** |
| **Multi-User** | `58d0cec` 高并发多人服务引擎 | `HybridPagedKVPool` + Radix Prefix Tree + `AsyncGateway` + NAX 分页注意力 + 控制台主开关 | 4-Agent `mixed_hol` TTFT 降 **46.6×**（`623 ms`）、断线 `0` 僵尸 | **完成** |
| **Stage 1** | `58d0cec` 无损短表与 `M=1..16` 核 | 64K 双语短表架构、T>0 Top-k 稳定性、`M=1..16` 泛化验证核 | 0.00% 精度损失，为 Stage 2 铺路 | **完成** |
| **Stage 2** | `3f35c84` (`milestone-20261226-draft-v4`) | Colab L4 Draft v4（修复 6 项缺陷：4-bit QAT / Scheduled Sampling / 4-Anchor）+ 64K 实证短表 | 8 场景 **`+6.63%`**、30 题均速 **`62.59 tok/s`**（`+10.3%`）、`10/10` | **完成** |
| **Route 3A** | `09e3f6c` (`milestone-20261226-route3a`) | 48 层循环感知双语 GPTQ+AWQ `mix18`（`8.94 GiB`）＋ 零尾数 `uint16_t` `VPT=8` 2-bit Metal 核 | 30 题 **`28/30`（93.3%）@ `59.99 tok/s`**；台湾繁中 **`4/4` 零简体**；15-Agent `15/15` @ `13.06 GiB` | **完成** |
| **三方对照** | `9dafdfb` 独立对照 `Neutrino-2` | 同机同题独立实测 `FermionResearch/Neutrino-2`（合规隔离、无训练接触） | `mix18` 精度 `28/30` 打平、解码快 **`+9.6%～+35%`**、Prefill 快 **~2×** | **完成** |
| **并发甜点** | `b28714e` → `af79a01` 并发与配比扫描 | `B=1..8` 逐槽拐点、`N=4..20` 错峰负载、23K KV 校准、单 GPU 闭环模拟 | M5 甜点 **6–8 人**；Max 128G **12–15 人**；Ultra 256G **20–30 人** | **完成** |
| **Route 3B** | 2.0–2.2 bpw Trellis/QTIP + 自写 LUT 核 | 评估报告已定案 | 实证非 NAX LUT 核会让 256K Prefill 慢近 2 倍，对 Max/Ultra 多人属负优化 | **理性搁置** |
| **文档与论文** | 完整技术论文 + 文档补齐 | `README.md`、`PROGRESS_LEDGER.md`、`PAPER_INKLING_TURBO_2026.md` | 全项目数据、公式、图表与原始文件对齐一致 | **完成** |
| **Auto Router** | `5c8afd9` 自动难度路由与 Sticky KV | Route A `effort_router.py`、`exact_effort=True` 自检修复、`StickyEffortCache`＋JSONL 回填、UI 胶囊标签、默认切 `k6_core4`＋`auto` | 日常 6 题 **`1.63×`（省 54% tokens）**、40 题 **`37/40`** 打平 | **完成** |
| **安全加固 `v0.1.1`** | `v0.1.1` 安全加固与授权合规 | `:18088` `0600` 随机 Bearer Token（Python＋SwiftUI）、SSRF 重定向／CGNAT／IPv6 与 MCP 协议防护、`safety.py` 补漏（`pytest`/`find`/`sed`/`search_text`/`$HOME`）、无密钥 CORS 收敛、`0700` KV Offload、Vision 50MP 防炸弹、Colab 安全加载、移除第三方 `genoffice` skill | 安全与网关测试 `22 passed`、Vision／Colab `7 passed`、macOS 控制台重编签署通过 | **完成** |
| **正式版 `v0.2.0`** | `v0.2.0` 全自动混合引擎、三层自评与全新控制台 | Multi-Row 分组 2-bit `VPT=8` 核（`1.05×–1.17×`）、`multi_user` `B=1` 分页 Draft v4（**`63.84 tok/s`**）、1-Token 模型自评（精简 FP16 前缀缓存 `50.2 MiB`，`123–185 ms`）、动态三段 `k4→k5→k6`＋实时 `UncertaintyEscalator`、自适应 SWA `INT8`、`ModelBackend`（`Inkling2`/`Qwen3-MoE`/`gpt-oss`）、可选 `L≤8` 树状草稿、全面重设计 SwiftUI 控制台（`⌘K` 指令面板、硬件一键优化、实时 `GPU K=4/5/6` 徽章）＋出厂默认切 `auto` | 8 领域 24 题 **`24/24`（100%）@ `75.1 tok/s`**（Peak `12.24 GiB`）；`multi_user` 单人 **`63.84 tok/s`**；`pytest 246 passed, 2 skipped`；`Inkling Turbo Console.app` 零警告签署通过 | **完成** |

---

## 三、关键架构决策记录（Decision Register）

1. **决策 D1 — 以 Route 3A `mix18` 作为主力方案，暂不投入 Route 3B（Trellis/QTIP）**：同机实测中，`mix18` 已达 `28/30`（与 Neutrino-2 打平）、繁中／JSON／编程速度领先 `+14%～+35%`，且原生 MLX `affine 2/3-bit` 可走 Metal 4 NAX Tensor Core，使 23K Prefill 达 `662–707 tok/s`（约为非 NAX 查表核 `356–429 tok/s` 的 **2 倍**）。
2. **决策 D2 — 多人模式默认锁定合理并发解码槽数（M5/Max `B=4`、Ultra `B=6`）＋ 推荐 `k6_core4`**：实测 `B=8` 在 128 专家 MoE 上导致专家并集翻倍、单人速度腰斩（`12.7 → 6.4 tok/s`）。锁定 `B=4`（Ultra `B=6`）搭配 `k6_core4` 可提升多人吞吐 `+19%～+28.5%` 并维持 `28/30` 最高分。
3. **决策 D3 — 15 人 × 256K 采购优先选 M5 Ultra 256 GB（而非 96 GB）**：每位 256K 用户占 `3.35 GiB`；96 GB 在默认 wired 上限（`~71 GiB`）下几乎没有空间留给 Radix 前缀缓存，而 256 GB 多出 `125 GiB` 专存 35–40 份完整 256K 项目缓存（`62–92 tok/s`，`TTFT p95 ≤ 0.16s`）。
4. **决策 D4 — 默认采用 `k6_core4` + `default_reasoning_effort=auto` + `force_reasoning_effort=false`**：40 题实测与 `k6_core5` 同为 `37/40` 打平且每轮耗时自 `77.5 → 71.4 ms`；路线 A 自动路由省下 54% 日常思考 tokens 并通过单调 sticky 保护 Prefix KV 缓存。

---

## 四、后续路线图

1. **新机开箱 5 分钟实测**：在 M5 Max 128 GB / M5 Ultra 256 GB 直接运行 `.venv/bin/python benchmarks/bench_sweet_spot.py` 校验 `hardware_profile.py` 自动预算。
2. **Metal 4 NAX 2-bit Grouped GEMM（`B=6..16`）**：合并同专家多请求权重读取，预估可再推高多人高批吞吐 **`+30%～+50%`**。
3. **多节点网关后端池**：在 `async_gateway.py` 增加前缀感知负载均衡（Prefix-Aware Routing），支持多台 Mac Studio 横向扩展。
