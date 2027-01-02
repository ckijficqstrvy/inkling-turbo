# Inkling-Turbo 项目进度与里程碑总账（Progress Ledger）

[English](../en/PROGRESS_LEDGER.md) | [繁體中文](../zh-TW/PROGRESS_LEDGER.md) | **简体中文**

- **最后更新**：2027-01-02（`v0.2.0+` 256K 三部曲 ＋ MoE NAX/3-bit 分组校准 ＋ 多对话 SSD 缓存）
- **仓库分支**：`main`（`https://github.com/ckijficqstrvy/inkling-turbo.git`）
- **实测基准机**：Apple M5 24 GB 统一内存（`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5）
- **当前状态**：**生产就绪（`v0.2.0+` 全自动混合引擎 ＋ 256K NAX Prefill／稀疏验证／24 GiB 多对话 SSD 缓存 ＋ 三层智能路由 ＋ 原生 SwiftUI 控制台）**

---

## 一、当前部署快照（Active Production State）

| 项目 | 当前配置／版本 | 验证状态 |
|---|---|---|
| **主力目标模型** | `models/inkling2-mini-mlx-3a-mix18`（18 层 GPTQ+AWQ 2-bit + 6 核心敏感层 3-bit，`8.94 GiB`） | 默认 **`k6_core4`**（`9/10` + `28/30` @ `59.99 tok/s`）；可选 `k6_core5`（`10/10` + `27/30` @ `53.17 tok/s`），40 题打平 `37/40` |
| **主力草稿与短表** | `models/inkling2-dflash2-zhtw`（Draft v4，4-bit STE QAT，SHA256 `08008414905fb13d`）＋ `65,536` 双语短表（`draft_max_ctx=0` 全 256K 启用，验证端完整 `200,058`） | `+6.63%` 胜 v3、`0.00%` 精度损耗（10 题 `10/10`）；英文思考 `47–77 tok/s`、繁中回复 `41–47 tok/s`、Python `67–85 tok/s` |
| **稀疏全局 KV 与 256K** | FWHT-128 `k8v4` ＋ **双通道（`A+B`）Quest 4K 解码与稀疏验证（`L≤16`）**＋ 256K NAX 全局 Prefill ＋ 自适应 SWA `INT8`（`3.35 GiB / 位 256K`） | 32K KL **-4.76×**；128K／250K Prefill 快 **`5.68×`／`4.45×`**（`248.1`／`154.6 p/s`）；256K `L=8` 验证快 **`7.93×`**（`601.9 → 75.90 ms`） |
| **默认思考路由** | `default_reasoning_effort=auto`（1-Token 自评 [`self_router.py`](../../src/inkling_turbo/self_router.py)＋动态 `k4→k5→k6`＋[`uncertainty.py`](../../src/inkling_turbo/uncertainty.py)） | 8 领域 24 题 **`24/24`（100%）@ `75.1 tok/s`**；FP16 前缀缓存 `50.2 MiB`（`123–185 ms`）；UI 实时展示 `GPU K=4/5/6` 徽章 |
| **服务与多对话缓存** | `solo_turbo`／`multi_user`（连续批处理＋`B=1` Draft v4＋效益感知 Radix＋默认开启 **`24 GiB` L2 SSD 多对话溢出**，`min_offload=1024`）＋ `Inkling Turbo Console.app` | `multi_user` 单人 **`63.84 tok/s`**；`B=4` 解码 **`+5.9%`**（`114.1 agg tok/s`）；256K `A→B→A` 切回命中 **`99.99%`**（`7.95 s` TTFT） |
| **备份与回归测试** | `models/VisualInference--Inkling-2-Mini-MLX-3bit`（`11.08 GiB`）· `.venv/bin/pytest tests/ -q` | **`280 passed, 2 skipped, 0 failed`** · 云端 Colab：**0 台运行中**（累计约 `~7.1 / 100 CU`） |

---

## 二、核心里程碑总表

| 里程碑 | 关键标签／提交 | 核心交付 | 代表性实测结果（M5 24 GB） | 状态 |
|---|---|---|---|---|
| **1. Metal 4 底座与 DFlash 2** | Phase 0–5 | Ring SWA、4 状态 O(1) 回滚、`d4h4`、DFlash 2 草稿＋Prompt Lookup＋Roofline EWMA、`oMLX` NAX／`moe_verify` 核 | JSON `122.15`、编程 `69.65`、9.6K Prefill `922.3 p/s`、`10/10` | **完成** |
| **2. 256K 分页 KV 与多人引擎** | Phase 6–10 · `58d0cec` | FWHT-128 `k8v4` 分页 KV、Quest 4K 稀疏解码、`HybridPagedKVPool`、64-tok 0-Copy Radix、`AsyncGateway` 零僵尸断线 | `3.35 GiB / 位 256K`、4-Agent TTFT **-46.6×**（`623 ms`）、`0` 僵尸 | **完成** |
| **3. 双语 Draft v4 与 Route 3A** | `milestone-20261226-draft-v4` · `milestone-20261226-route3a` · `af79a01` | 64K 双语短表＋4-bit QAT Draft v4；48 层 GPTQ+AWQ `mix18`（`8.94 GiB`）＋`VPT=8` 2-bit 核；隔离对照 `Neutrino-2`；并发配比扫描 | **`28/30`（93.3%，台湾繁中 `4/4` 零简体）**、胜 `Neutrino-2` 解码 `+9.6%～35%`／Prefill `~2×`；M5 **6–8**、Max **12–15**、Ultra 256G **20–30 人** | **完成** |
| **4. 安全加固与合规** | `v0.1.1` | `:18088` `0600` Bearer Token（Python＋SwiftUI）、SSRF／CGNAT／IPv6 与 MCP 防护、`safety.py` 补漏、CORS 收敛、`0700` KV Offload、Vision 50MP 防护 | 安全／网关 `22 passed`、Vision／Colab `7 passed` | **完成** |
| **5. 全自动混合引擎与新控制台** | `v0.2.0` | 分组 2-bit `VPT=8` 核、`multi_user` `B=1` Draft v4、三层智能自评（1-Token 自评＋动态 `k4→k5→k6`＋`UncertaintyEscalator`）、自适应 SWA `INT8`、`ModelBackend`（`Inkling2`/`Qwen3-MoE`/`gpt-oss`）、全新 SwiftUI 控制台（`⌘K`、Autopilot） | 8 领域 **`24/24` @ `75.1 tok/s`**、`multi_user` 单人 **`63.84 tok/s`** | **完成** |
| **6. 双通道稀疏 KV 升级** | `5c21886` | 单人与多人批处理 Quest 4K 升级为双通道 A（上界）＋B（盒中点质心），含异质批次防重复选页（`-1e20 > -1e30`） | 32K KL **-4.76×**（`0.2006 → 0.0421`）、Top-1 `95.8%`、零额外内存、256K `32.43 tok/s`、`247 passed` | **完成** |
| **7. MoE 校准与 256K 三部曲** | `2027-01-02` | 分组 3-bit `VPT=8` 核＋M5 NAX `>=64` 阈值校准＋效益感知 Radix 淘汰；256K NAX 全局 Prefill（含逐层峰值保护与末 2047 token 草稿捕捉）；256K 双通道稀疏分页验证（`L≤16`）＋`draft_max_ctx=0`；24 GiB 多对话 SSD 尾端快照（`INT8` 兼容、`min_offload=1024`） | 短中 Prefill **`+66%～+229%`**、128K／250K Prefill **`5.68×`／`4.45×`**、256K `L=8` 验证 **`7.93×`**、256K `A→B→A` 命中 **`99.99%`**、`10/10`、`280 passed` | **完成** |

---

## 三、关键架构决策记录（Decision Register）

1. **决策 D1 — 采纳 Route 3A `mix18`，搁置 Route 3B（Trellis/QTIP）**：`mix18` 与 `Neutrino-2` 精度打平（`28/30`）、繁中／JSON／编程快 `+14%～+35%`，且原生 `affine 2/3-bit` 可走 Metal 4 NAX，使 Prefill 达 `662–707 tok/s`（非 NAX 查表核 `356–429 tok/s` 的近 **2 倍**）。
2. **决策 D2 — 锁定并发解码槽数（M5/Max `B=4`、Ultra `B=6`）＋ 默认 `k6_core4`**：`B=8` 会让 128 专家并集翻倍、单人腰斩（`12.7 → 6.4 tok/s`）；`k6_core4` 较 `k6_core5` 多 `+19%～+28.5%` 多人吞吐并维持 `28/30`。
3. **决策 D3 — 15 人 × 256K 采购首选 M5 Ultra 256 GB（而非 96 GB）**：15 人零共享需 `50.2 GiB` KV + `8.94 GiB` 权重；96 GB 几乎塞满 `~71 GiB` wired 上限，256 GB 则保留 `125 GiB` 给跨轮 Radix 缓存（`62–92 tok/s`，`TTFT p95 ≤ 0.16s`）。
4. **决策 D4 — 默认启用 `default_reasoning_effort=auto`（三层自评＋动态 `k4→k5→k6`）**：省下简单题 54% 思考 token（日常 6 题快 `1.63×`），难题自动免重启升档至 `K=5/6` 并保护 Prefix KV 缓存。
5. **决策 D5 — HorizonKV 评估、`Qwen4-35B-A3B` 换模与树状验证取舍（2026-12-30）**：
   - **已采纳**：零额外内存的双通道 A+B 评分（`5c21886`）。
   - **留待需求触发**：主动 NVMe 冷页分页（`pread + F_NOCACHE`）已在本机实测可行（1M GPU KV 自 `12.25 GiB → 536 MiB`、`23.4×`、预估 `ri=16` 达 `28.8 tok/s`），待真有 >256K 需求再做成可选开关。
   - **不采纳**：(1) 不在本机 24 GB Mac 换用 `Qwen4-35B-A3B`（4/3-bit 超出 24 GB，唯一塞得进的 `2bit-24GB` 常驻 `13.6 GiB` 且无 DFlash2/MTP）；(2) 暂不写 48 层 Fused Metal Tree Verify（在 `153 GB/s` M5 上繁中已达 `41–47 tok/s`／`44–63 字/秒`，维护成本远高于 `+5–10%` 边际加速）。
6. **决策 D6 — Basalt 借鉴评估与 256K 极速三部曲（2027-01-02）**：
   - **已采纳（第一轮无损加速）**：新增 `gather_qmm_grouped_b3`（`m≤4` 3-bit `VPT=8` 专家分组核）、校准 M5 NAX MoE 阈值（`grouped_b2≥8`、`grouped_b3≥12`、`NAX≥64`，非 NAX 保持 `4×num_experts`）与效益感知 Radix 淘汰；短中提示词 Prefill 快 **`+65.9%～+228.8%`**、多人 `B=4` 解码快 **`+5.9%`**、零额外显存且 10 题精度 **`10/10`**。
   - **已采纳（第二轮 256K 三部曲）**：(1) `>=20 GB` 机型解锁 256K Metal 4 NAX 全局 Prefill（搭配逐全局层 `mx.eval` 防止反量化缓冲堆叠，并将 Chunked Prefill 草稿捕捉收敛至最后 `2,047` token），实测 128K／250K Prefill 快 **`5.68×`／`4.45×`**（`248.1`／`154.6 p/s`，Peak `14.30`／`15.25 GiB`）；(2) 新增 `paged_verify_attention_k8v4_sparse_gated` 并将 `draft_max_ctx` 默认改为 `0`（不限长），256K `L=8` 验证自 `601.9 ms` 降至 **`75.90 ms`（`7.93×`）**；(3) 借鉴 `Qwen4-35B-A3B-turbo`（`08a2cf3`）默认开启 `24 GiB` SSD 多对话缓存＋`min_offload=1024`＋非 64 对齐 `TerminalSnapshot`＋`INT8` SWA 便携序列化＋优先比较 SSD 更长命中，实测 256K `A→B→A` 切回命中 **`99.99%`**（`7.95 s` TTFT）。
   - **已实测驳回**：(1) **`B=2..4` 多槽同时批处理 DFlash 2 验证**：在真实 `mix18 + Draft v4` 实测反比单 token 连续批处理慢 **`-15.0%～-43.7%`**（128 专家并集扩张＋逐槽草稿回滚开销），已完整回退；(2) **同层按专家切分 2/3-bit 混合派发**：因双 kernel 启动与切分/拼接开销，实测 `B=1` 单 token 慢 **`-14.2%`**、`B=2 L=8` 慢 **`-2.4%`**，在量化前即止损。

---

## 四、后续路线图

1. **新机开箱 5 分钟实测**：在 M5 Max 128 GB / M5 Ultra 256 GB 运行 `.venv/bin/python benchmarks/bench_sweet_spot.py`，校验实机带宽与 `hardware_profile.py` 自动预算。
2. **Metal 4 NAX 2-bit Grouped GEMM（`B=6..16`）**：合并跨槽同专家权重读取，预估把单台 M5 Ultra 多人高批吞吐再推高 **`+30%～+50%`**。
3. **可选 512K–1M 主动 NVMe 冷页分页（`--kv-nvme-paging`）**：若未来在 24 GB Mac 上出现 >256K 单人超长文刚需，直接基于已验证的 `pread + F_NOCACHE` 双通道原型落地。
4. **多节点网关后端池**：团队超过 25–30 人时在 `async_gateway.py` 加入前缀感知多节点路由（Prefix-Aware Routing），横向扩展多台 Mac Studio。
