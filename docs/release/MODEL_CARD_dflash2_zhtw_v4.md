---
license: apache-2.0
base_model: incoai/Inkling-2-Mini-DFlash2
tags:
  - mlx
  - dflash2
  - speculative-decoding
  - inkling2
  - zh-tw
  - qat
language:
  - en
  - zh
---

# Inkling-2-Mini DFlash 2 `zh-TW` v4 + 64K Bilingual Shortlist (Draft Model Card)

> **Status:** Local draft only — **not yet published to Hugging Face.** Replace `<YOUR_HF_ORG>` and author placeholders before release.

## Summary (English)

Stage 2 Draft v4 fine-tunes Apache-2.0 [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) with 4-bit STE QAT and ships with a companion `65,536`-token hybrid empirical-bilingual draft shortlist (`shortlist_empirical.npy`). Because the target verifier always computes logits over the full `200,058` vocabulary, speculative decoding remains **mathematically lossless (`0.00%` accuracy loss)**.

- **Training highlights (Google Colab L4, 1,600 steps, ~6.0 CU):**
  - Target-matched feature extraction (incl. 100 local Apple M5 on-policy trajectories from deployed 3-bit MLX)
  - FP32 master weights + 36-layer 4-bit `affine gs=64` STE QAT
  - Unbiased tail-bucketed KL (`Student-Top8 ∪ Teacher-Top16`) + Markov scheduled sampling
  - Dense 4-anchor stratified sampling + EMA + anti-forgetting L2 regularization
  - Validation loss dropped `3.063 → 2.742` (`+12.3%` zh-TW `t=1.0` acceptance)
- **M5 24 GB interleaved A/B vs Draft v3:** **`+6.63%`** overall across 8 scenarios (Thinking `+7.19%`, Non-Thinking `+6.07%`), **`+10.27%`** mean decode on the 30-item extended suite (`56.76 → 62.59 tok/s` on 3-bit), Greedy token-exact (`base == v4: True`).

### Lineage & Clean-Room Declaration
- **100% Apache-2.0 lineage:** Fine-tuned strictly from `incoai/Inkling-2-Mini-DFlash2` using on-policy trajectories of `thinkingmachines/Inkling-2-Mini`.
- **Zero `FermionResearch/Neutrino-2` contamination:** No weights, outputs, logits, trajectories, or code from `Neutrino-2` were used at any stage.

### Files & SHA-256 Manifest

| File | SHA-256 |
|---|---|
| `config.json` | `d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa` |
| `model.safetensors` | `08008414905fb13d6a1ff8669be1ab37812ed59683fda4b07ea716e5fc718911` |
| `shortlist_empirical.npy` | `4be8eb569ae0e0cd47b5ab05f3e19fbf3a3c29b1f1681589b35134459eed17b7` |

### Limitations
- Designed exclusively for `Inkling-2-Mini` (`target_layer_ids = [5, 23, 41, 48]`, `block_size = 8`).
- `shortlist_empirical.npy` accelerates only the draft proposal head; if used standalone without `inkling-turbo`, load only `model.safetensors` and `config.json`.

---

## 繁體中文摘要（zh-TW）
本草稿模型為 Apache-2.0 `incoai/Inkling-2-Mini-DFlash2` 之 Stage 2 Draft v4 4-bit QAT 微調版，隨附 65,536 混合實證雙語短表（`shortlist_empirical.npy`）。驗證端始終維持完整 200,058 詞表，數學保證 **0.00% 精度損失**；於 M5 24 GB 八場景溫控 A/B 較 v3 提速 **`+6.63%`**、30 題均速 **`+10.27%`**，Greedy 與主模型逐 token 完全一致。**零接觸 `FermionResearch/Neutrino-2`**，100% Apache-2.0 血統。

## 简体中文摘要（zh-CN）
本草稿模型为 Apache-2.0 `incoai/Inkling-2-Mini-DFlash2` 的 Stage 2 Draft v4 4-bit QAT 微调版，附带 65,536 混合实证双语短表（`shortlist_empirical.npy`）。验证端始终保持完整 200,058 词表，数学保证 **0.00% 精度损失**；在 M5 24 GB 八场景温控 A/B 较 v3 提速 **`+6.63%`**、30 题均速 **`+10.27%`**，Greedy 与主模型逐 token 完全一致。**零接触 `FermionResearch/Neutrino-2`**，100% Apache-2.0 血统。
