# Inkling-Turbo：面向 Apple Silicon 统一内存架构的循环式稀疏混合专家模型（Looped MoE）极速推理、双语低位宽量化与高并发 256K 服务系统

[English](../en/PAPER_INKLING_TURBO_2026.md) | [繁體中文](../zh-TW/PAPER_INKLING_TURBO_2026.md) | **简体中文**

**作者**：[Author Name / Organization]  
**日期**：2026-12-26  
**代码与实测归档**：`inkling-turbo`（`main` 分支，Apache-2.0 许可）  
**测试基准平台**：Apple M5 24 GB 统一内存（`153 GB/s` · macOS 27.3 · Metal 4 MPP · MLX 0.32.5）

---

## 摘要（Abstract）

循环式细粒度混合专家模型（Looped Fine-Grained MoE，以 Thinking Machines Lab 开源的 **Inkling-2-Mini / `inkling2_loop`** 为代表，26.4B 总参数、128 专家、24 个实体层展开为 48 个逻辑层）在极小权重体积下展现了优异的长程推理与编程能力，却在端侧统一内存（Apple Silicon）上面临四重结构性瓶颈：（1）循环访问导致单 token 内存带宽搬运放大（纯 1-token 自回归受限于 `~32–36 tok/s` 带宽墙）；（2）高熵繁体中文生成使通用投机草稿接受长度骤降（`τ ≈ 1.7–1.9`）；（3）传统 2-bit 量化跨循环误差放大与 Metal 核尾数空转；（4）256K 长文本多人并发下的 KV 内存爆炸与队头阻塞。

本文提出并实现了端到端专用推理与服务系统 **Inkling-Turbo**，整合四大贡献：
1. **Metal 4 深度算子融合与零尾数 2-bit 专核**：融合 ShortConv/QKV/RoPE、深度残差、M5 NAX 分段排序 MoE（适配 Apache-2.0 `oMLX` v0.8.5），并设计零尾数向量化 `uint16_t` `VPT=8` 2-bit `gs=64` 核（单层 MoE 验证提速 **`1.37×–1.66×`**，每次 48 层验证省 `33 ms`）。
2. **48 层循环感知双语 GPTQ+AWQ 混合 2/3-bit 量化（Route 3A `mix18`）**：保留循环核心出口 6 层（`[10, 13, 14, 15, 16, 17]`）为 3-bit、其余 18 层压至 2-bit，将 2-bit 验证 KL 较 RTN 砍半（`0.3936 → 0.2028`），权重体积从 `11.08 GiB` 降至 **`8.94 GiB`**，30 题进阶评测从 `24/30` 跃升至 **`28/30`（93.3%，台湾繁中 `4/4` 零简体字）**。
3. **繁体中文无损投机解码（64K 双语短表 ＋ 4-bit QAT Draft v4）**：修复六大蒸馏缺陷，验证端保持完整 `200,058` 词表（`0.00%` 精度损失），8 场景温控 A/B 全面提速 **`+6.63%`**（30 题均速 `+10.27%`）。
4. **256K 混合分页 KV 池与连续批处理多人引擎**：结合 40 层 SWA 1024 环形缓存、8 层 FWHT-128 `k8v4` 分页量化、Quest 64-token 页面稀疏注意力（每位 256K 活跃用户仅占 **`3.35 GiB`**，5.8K→22.9K 解码保持 `O(1)` 恒定速度）与 64-token 0-Copy Radix 前缀树。

在同一台 **Apple M5 24 GB** 实机对照中，Route 3A `mix18` 在 30 题精度上追平隔离对照 `FermionResearch/Neutrino-2`（**`28/30` vs `28/30`**），全任务平均解码速度领先 **`+9.6%`**（繁中／JSON／编程领先 **`+14%～+35%`**），长文本 Prefill 快近 **2 倍**（`662–707` vs `356–429 tok/s`）。

---

## 1. 问题定义与 Roofline 物理墙

`Inkling-2-Mini` 将 24 个实体层展开为 48 次逻辑层访问：

$$L_{\text{logical}} = \underbrace{6}_{\text{Prelude }(0..5)} + \underbrace{12 \times 3}_{\text{Recurrent Core }(6..17)} + \underbrace{6}_{\text{Coda }(18..23)} = 48$$

在基础版 Apple M5（`153 GB/s` 统一内存带宽）上，单 token 自回归解码严格受限于内存带宽：

$$\text{TPS}_{\text{roofline}}(B=1) = \frac{B_{\text{mem}}}{M_{\text{step}}} \approx \frac{153\text{ GB/s}}{2.15\text{–}2.40\text{ GB/tok}} \approx 64\text{–}71\text{ tok/s}$$

---

## 2. 系统架构

```mermaid
flowchart TD
    Clients["OpenAI / Anthropic / Ollama 兼容客户端（含 Magpie / IDE / 办公 Agent）"] --> GW["AsyncGateway（零 MLX · 断线零僵尸取消）"]
    GW --> Mode{"主服务模式开关"}
    Mode -->|"solo_turbo (B=1)"| Solo["DFlash 2 Draft v4 (64K 短表) + Prompt Lookup + Roofline 回退"]
    Solo --> Verify["48 层验证 (VPT=8 2-bit / NAX 3-bit) + O(1) 四状态回滚"]
    Mode -->|"multi_user (256K)"| Sched["连续批处理 + Chunked Prefill + 64-tok Radix 前缀树"]
    Sched --> Pool["HybridPagedKVPool (SWA 1024 + FWHT-128 k8v4 + Quest 4K)"]
    Pool --> Fwd["forward_paged (Metal 4 NAX band_attention_nax + k6_core4)"]
```

[`hardware_profile.py`](../../src/inkling_turbo/hardware_profile.py) 在启动时自动读取 `hw.memsize` 与 `iogpu.wired_limit_mb`，为 24–256+ GB Mac 动态分配安全的 KV 池、前缀缓存与并发槽位上限。

---

## 3. 核心方法

- **Metal 4 融合核（`src/inkling_turbo/kernels/`）**：融合 4-tap `sconv`、QK L2 Clip、Value Norm、RoPE、1-pass 环形／全局门控注意力、`depth_mix` / `attention_residual` / `message_gates`，以及改写自 Apache-2.0 `oMLX` v0.8.5 的 `moe_nax.py` 与 `moe_verify.py`。
- **256K 混合分页 KV 池（`paged_cache.py`）**：每 64-token 不可变分页精确占：

$$B_{\text{page}} = 8_{\text{global}} \times 8_{\text{kv\_heads}} \times (8192 + 128 + 4096 + 128 + 256 + 256)\text{ B} = 835,584\text{ B} = 0.796875\text{ MiB}$$

  等效 `12.75 KiB/tok`，每位 256K 用户总 KV 成本仅 **`3.35 GiB`**。
- **Stage 1 + 2 Draft v4**：65,536 混合实证双语短表（`shortlist.py`）将草稿头计算降至 `32.8%` 且保持 `0.00%` 验证端损失；Colab L4 4-bit STE QAT（`val_loss 3.063 → 2.742`）带来 `+6.63%` 综合加速。
- **Route 3A `mix18` + `VPT=8` 2-bit 核**：循环感知双语 GPTQ+AWQ 将 KL 误差减半，保留核心出口 6 层为 3-bit 达 `28/30 @ 8.94 GiB`；零尾数 `uint16_t` `VPT=8` 核将验证 `down_proj` 提速 **1.66×**。

---

## 4. 核心实验结果（Apple M5 24 GB）

| 配置 | 权重 | 10 题 | 30 题 | 台湾繁中严格 | 均速 | Prefill (2K–23K) |
|---|---:|---:|---:|---:|---:|---:|
| Strata `0.1.72`（无草稿） | ~11.7 GiB | 基线 | — | — | ~32.7 tok/s | 478 p/s |
| 旧 `3-bit` + `k5_core3` + Draft v4 | 11.08 GiB | 10/10 | 24/30 | 2/4（4 简体） | 62.59 tok/s | ~700–1,000 p/s |
| **Route 3A `mix18` + `k6_core5`** | **8.94 GiB** | **10/10** | 27/30 | **4/4（0 简体）** | 53.17 tok/s | **662–707+ p/s** |
| **Route 3A `mix18` + `k6_core4`** | **8.94 GiB** | 9/10 | **28/30** | **4/4（0 简体）** | **59.99 tok/s** | **662–707+ p/s** |
| 隔离对照 `Neutrino-2` + Draft v4 | 4.84 GB (5.26 GiB RSS) | 10/10 | **28/30** | 4/4（0 简体） | 54.74 tok/s | 356–429 p/s |

完整的 `B=1..8` MoE 专家并集扫描（`E_active(B) ≈ E(1 - (1 - k/E)^B)`）、23K `O(1)` 解码校准及 M5 Max / Ultra 闭环配比详见 [`MULTI_USER_SIZING_20261226.md`](MULTI_USER_SIZING_20261226.md)。

---

## 5. 负面实验与未来工作
- 已淘汰：盲目 3-bit→2-bit RTN、跳过 Pass 3（`1/10–2/10`）、`block_size=12/16`、独立 3-bit 草稿 `lm_head`、纯量 `coalesced_qmv_3bit`、小规模 60 样本 LoRA、M5 24 GB 上 `max_batch_size=8` 与 Route 3B 非 NAX 查表核。
- 路线图：**Metal 4 NAX 2-bit Grouped GEMM（`B=6..16`）** 与 **多节点前缀感知网关池**。

---

## 附录：原始数据与合规声明
本项目代码与衍生权重 100% 基于 Apache-2.0 上游模型（`thinkingmachines/Inkling-2-Mini`、`incoai/Inkling-2-Mini-DFlash2`）与 `oMLX` v0.8.5；`FermionResearch/Neutrino-2` 仅于隔离环境做数值对照，零训练／代码／权重接触。原始 JSON：[`dflash2_v4_ab.json`](../../benchmarks/results/dflash2_v4_ab.json)、[`dflash2_v4_accuracy_30.json`](../../benchmarks/results/dflash2_v4_accuracy_30.json)、[`route3a_mix18_k6c4_vpt8_acc30.json`](../../benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json)、[`route3a_mix18_k6c5_acc30.json`](../../benchmarks/results/route3a_mix18_k6c5_acc30.json)、[`route3a_mix18_multi_15a.json`](../../benchmarks/results/route3a_mix18_multi_15a.json)、[`neutrino2_comparison.json`](../../benchmarks/results/neutrino2_comparison.json)、[`route3a_concurrency_sweep.json`](../../benchmarks/results/route3a_concurrency_sweep.json)、[`route3a_sweet_spot.json`](../../benchmarks/results/route3a_sweet_spot.json)。
