---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - mlx
  - apple-silicon
  - inkling2
  - gptq
  - awq
  - moe
  - quantized
language:
  - en
  - zh
---

# Inkling-2-Mini MLX Route 3A `mix18` (Draft Model Card)

> **Status:** Local draft only — **not yet published to Hugging Face.** Replace `<YOUR_HF_ORG>` and author placeholders before release.

## Summary (English)

`inkling2-mini-mlx-3a-mix18` is a loop-aware, bilingual GPTQ+AWQ mixed 2/3-bit MLX quantization of Apache-2.0 [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`, 26.4B total / 3.4B active, 24 physical layers expanded to 48 logical visits).

- **Quantization method:** 256 decontaminated bilingual calibration sequences (40% Taiwan Traditional Chinese / thinking / Agent JSON, 30% Python, 20% Math, 10% English), 48-visit loop-aware exact `w13` Hessians (`[2304, 2304]`), 3,072 independent expert `down_proj` Hessians (`[1152, 1152]`), 9-step BF16-scale group clipping (AWQ), and 8-expert batched Cholesky GPTQ.
- **Mixed precision layout:** 18 layers packed to MLX `affine 2-bit, group_size=64` + 6 loop-sensitive core exit layers (`[10, 13, 14, 15, 16, 17]`) kept at `3-bit` (`8.94 GiB` resident weight footprint, `-2.14 GiB` vs standard 3-bit).
- **Recommended companion:** Stage 2 Draft v4 (`MODEL_CARD_dflash2_zhtw_v4.md`) + `VPT=8` 2-bit Metal verify kernel in `inkling-turbo`.

### Measured Benchmarks (Apple M5 24 GB, macOS 27.3, MLX 0.32.5)

| Routing | 10-Item Std | 30-Item Ext | zh-TW Strict (`Z01–Z04`) | 30-Item Mean Decode | Prefill (2K–23K) |
|---|---:|---:|---:|---:|---:|
| **`k6_core4` (Default)** | 9/10 | **28/30 (93.3%)** | **4/4 (0 simp.)** | **59.99 tok/s** | **662–707+ tok/s** |
| **`k6_core5` (Balanced)** | **10/10** | 27/30 (90.0%) | **4/4 (0 simp.)** | 53.17 tok/s | **662–707+ tok/s** |

### Lineage & Clean-Room Declaration
- **100% Apache-2.0 lineage:** Quantized strictly from `thinkingmachines/Inkling-2-Mini` (Apache-2.0).
- **Zero `FermionResearch/Neutrino-2` contamination:** No weights, outputs, logits, calibration data, or code from `Neutrino-2` were used at any stage.

### Files & SHA-256 Manifest

| File | SHA-256 |
|---|---|
| `config.json` | `11fb106124ee2fc5dc0f192b610bde6a275fb366679ac02de002aad49b2bbebe` |
| `generation_config.json` | `a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7` |
| `chat_template.jinja` | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |
| `model.safetensors.index.json` | `4b05b1e84c28997ed0bda98322ad55a1e44a46786d180596831adad26d05dc5a` |
| `model-00001-of-00003.safetensors` | `03230ae8c347015cb1aa6d2099f35b58a85ecac91759b00d9176593e1e070096` |
| `model-00002-of-00003.safetensors` | `e178839f0922180e78a7ca2ee1ef01ee71142a732d067c909b7ba6260bfa2007` |
| `model-00003-of-00003.safetensors` | `d67b1c1fb41514579bf9779aa694ed04043486350694fbf137fc4685385a4059` |
| `special_tokens_map.json` | `c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0` |
| `tokenizer.json` | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| `tokenizer_config.json` | `bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636` |

### Limitations
- Tailored for Apple Silicon MLX (`inkling-turbo`); best performance on Apple M5 with Metal 4 NAX and `VPT=8` 2-bit kernel.
- Not verified on M1–M4 hardware yet; CUDA/ROCm deployments are not supported.

---

## 繁體中文摘要（zh-TW）
本模型為 Apache-2.0 `thinkingmachines/Inkling-2-Mini` 之 48 層循環感知雙語 GPTQ+AWQ 混合 2/3-bit MLX 量化版（18 層 2-bit＋6 核心敏感層 `[10, 13, 14, 15, 16, 17]` 保留 3-bit，常駐權重 `8.94 GiB`）。於 Apple M5 24 GB 搭配 Draft v4 與 `k6_core4` 預設達成 30 題 **`28/30`（93.3%，台灣繁中 `4/4` 零簡體字）@ `59.99 tok/s`**；`k6_core5` 達成標準 `10/10`＋進階 `27/30`。**零接觸 `FermionResearch/Neutrino-2`**，100% Apache-2.0 血統。

## 简体中文摘要（zh-CN）
本模型为 Apache-2.0 `thinkingmachines/Inkling-2-Mini` 的 48 层循环感知双语 GPTQ+AWQ 混合 2/3-bit MLX 量化版（18 层 2-bit＋6 个核心敏感层 `[10, 13, 14, 15, 16, 17]` 保留 3-bit，常驻权重 `8.94 GiB`）。在 Apple M5 24 GB 搭配 Draft v4 与 `k6_core4` 默认配置达到 30 题 **`28/30`（93.3%，台湾繁中 `4/4` 零简体字）@ `59.99 tok/s`**；`k6_core5` 达到标准 `10/10`＋进阶 `27/30`。**零接触 `FermionResearch/Neutrino-2`**，100% Apache-2.0 血统。
