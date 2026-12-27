# Inkling-Turbo: High-Speed Looped MoE Inference, Bilingual Low-Bit Quantization, and 256K Multi-User Serving on Apple Silicon

**English** | [繁體中文](../zh-TW/PAPER_INKLING_TURBO_2026.md) | [简体中文](../zh-CN/PAPER_INKLING_TURBO_2026.md)

**Author:** [Author Name / Organization]  
**Date:** 2026-12-26  
**Code & Artifacts:** `inkling-turbo` (`main`, Apache-2.0)  
**Benchmark Platform:** Apple M5 24 GB Unified Memory (`153 GB/s` · macOS 27.3 · Metal 4 MPP · MLX 0.32.5)

---

## Abstract

Looped fine-grained Mixture-of-Experts (MoE) architectures — exemplified by Thinking Machines Lab's Apache-2.0 **Inkling-2-Mini (`inkling2_loop`)**, which expands 24 physical layers into 48 logical visits — achieve strong reasoning and coding quality at compact parameter counts, yet hit four structural walls on Apple Silicon unified memory: (1) loop-amplified memory-bandwidth demand (~`32–36 tok/s` ceiling for 1-token decoding), (2) high-entropy Traditional Chinese (`zh-TW`) generation causing draft acceptance collapse (`τ ≈ 1.7–1.9`), (3) cross-pass error amplification in naive 2-bit quantization paired with SIMD tail waste, and (4) KV memory explosion and head-of-line blocking under 256K multi-user serving.

**Inkling-Turbo** addresses all four bottlenecks end-to-end:
1. **Metal 4 Operator Fusion & Zero-Tail 2-bit Kernel:** Fuses ShortConv/QKV/RoPE, depth residuals, M5 NAX segmented MoE with softcapped SwiGLU epilogue, and a zero-tail vectorized `uint16_t` `VPT=8` 2-bit `gs=64` kernel (**`1.37×–1.66×`** per-layer verify speedup, saving `33 ms` per 48 visits).
2. **Loop-Aware Bilingual GPTQ+AWQ `mix18` (Route 3A):** Keeps 6 loop-sensitive core exit layers (`[10, 13, 14, 15, 16, 17]`) at 3-bit and quantizes the remaining 18 layers to 2-bit, cutting validation KL in half vs RTN (`0.3936 → 0.2028`), shrinking weights from `11.08 GiB` to **`8.94 GiB`**, and raising 30-item extended accuracy from `24/30` to **`28/30` (93.3%, zh-TW `4/4` zero Simplified Chinese leakage)**.
3. **Lossless zh-TW Speculative Decoding (64K Shortlist + 4-bit QAT Draft v4):** Fixes six distillation defects while keeping the verifier on the full `200,058` vocabulary (`0.00%` accuracy loss), yielding **`+6.63%`** on 8-scenario interleaved A/B (`+10.27%` mean on 30 items).
4. **256K Hybrid Paged KV Pool & Continuous Batching:** Combines 40 SWA ring layers (`W=1024`), 8 FWHT-128 `k8v4` paged Global layers with Quest 64-token page Top-K sparsity (**`3.35 GiB` per active 256K user**, `O(1)` decode from 5.8K to 22.9K), and a 64-token 0-Copy Radix Prefix Tree.

In same-machine Apple M5 24 GB evaluation against clean-room `FermionResearch/Neutrino-2`, Route 3A `mix18` ties **`28/30`** accuracy, runs **`+9.6%` faster** mean decode (`+14%` to `+35%` on zh-TW/JSON/Python), and delivers **`~2×` faster long-context Prefill** (`662–707` vs `356–429 tok/s`).

---

## 1. Problem Formulation & Roofline

`Inkling-2-Mini` expands 24 physical layers into 48 logical layer visits:

$$L_{\text{logical}} = \underbrace{6}_{\text{Prelude }(0..5)} + \underbrace{12 \times 3}_{\text{Recurrent Core }(6..17)} + \underbrace{6}_{\text{Coda }(18..23)} = 48$$

With 40 SWA visits (`W=1024`), 8 Global visits (`layers 5, 11, 17, 23`), and 128 routed experts (`top_k=8`, `hidden=2304`, `inter=1152`), single-token decoding on M5 (`153 GB/s`) is strictly memory-bandwidth bound:

$$\text{TPS}_{\text{roofline}}(B=1) = \frac{B_{\text{mem}}}{M_{\text{step}}} \approx \frac{153\text{ GB/s}}{2.15\text{–}2.40\text{ GB/tok}} \approx 64\text{–}71\text{ tok/s}$$

---

## 2. System Architecture

```mermaid
flowchart TD
    Clients["OpenAI / Anthropic / Ollama Clients (incl. Magpie / IDE / Office Agents)"] --> GW["AsyncGateway (Zero-MLX, Zero-Zombie Cancel)"]
    GW --> Mode{"Master Serving Switch"}
    Mode -->|"solo_turbo (B=1)"| Solo["DFlash 2 Draft v4 (64K Shortlist) + Prompt Lookup + Roofline Fallback"]
    Solo --> Verify["48-Visit Verify (VPT=8 2-bit / NAX 3-bit) + O(1) 4-State Rollback"]
    Mode -->|"multi_user (256K)"| Sched["Continuous Batching + Chunked Prefill + 64-tok Radix Prefix Tree"]
    Sched --> Pool["HybridPagedKVPool (SWA 1024 + FWHT-128 k8v4 + Quest 4K)"]
    Pool --> Fwd["forward_paged (Metal 4 NAX band_attention_nax + k6_core4)"]
```

[`hardware_profile.py`](../../src/inkling_turbo/hardware_profile.py) automatically derives safe KV pool, prefix cache, and default batch caps from `hw.memsize` and `iogpu.wired_limit_mb` across 24–256+ GB Macs.

---

## 3. Core Methods

- **Metal 4 Fused Kernels (`src/inkling_turbo/kernels/`):** Fuses 4-tap `sconv`, QK L2 clip (`22.6274`), Value Norm, RoPE, 1-pass Ring/Global gated attention, `depth_mix` / `attention_residual` / `message_gates`, plus M5 NAX segmented MoE (`moe_nax.py`) and L2 expert-ordered verify QMV (`moe_verify.py`, adapted from Apache-2.0 `oMLX` v0.8.5).
- **256K Hybrid Paged KV Pool (`paged_cache.py`):** Per 64-token immutable page:

$$B_{\text{page}} = 8_{\text{global}} \times 8_{\text{kv\_heads}} \times (8192 + 128 + 4096 + 128 + 256 + 256)\text{ B} = 835,584\text{ B} = 0.796875\text{ MiB}$$

  Yields `12.75 KiB/tok` → `3.1875 GiB` Global KV per 256K user + `0.16 GiB` SWA/Conv = **`3.35 GiB` total**. Chained BLAKE2b hashing enables 0-Copy Radix prefix sharing with exact `BoundarySnapshot` / `TerminalSnapshot` restore.
- **Stage 1 + 2 Draft v4:** 65,536 hybrid empirical-bilingual shortlist (`shortlist.py`) cuts draft head compute to `32.8%` with `0.00%` verifier loss. Colab L4 4-bit STE QAT (`val_loss 3.063 → 2.742`, `+12.3%` zh-TW `t=1.0` acceptance) adds `+6.63%` across 8 scenarios.
- **Route 3A `mix18` + `VPT=8` 2-bit Kernel:** Loop-aware bilingual GPTQ+AWQ halves 2-bit KL (`0.3936 → 0.2028`); retaining loop-exit layers `[10, 13, 14, 15, 16, 17]` at 3-bit hits `28/30` at `8.94 GiB`. Replacing `VPT=16` with zero-tail `uint16_t` `VPT=8` accelerates verify `down_proj` by **1.66×**.

---

## 4. Key Experimental Results (Apple M5 24 GB)

| Config | Weights | 10-Item | 30-Item | zh-TW Strict | Mean Speed | Prefill (2K–23K) |
|---|---:|---:|---:|---:|---:|---:|
| Strata `0.1.72` (no draft) | ~11.7 GiB | Base | — | — | ~32.7 tok/s | 478 p/s |
| Old `3-bit` + `k5_core3` + Draft v4 | 11.08 GiB | 10/10 | 24/30 | 2/4 (4 simp.) | 62.59 tok/s | ~700–1,000 p/s |
| **Route 3A `mix18` + `k6_core5`** | **8.94 GiB** | **10/10** | 27/30 | **4/4 (0 simp.)** | 53.17 tok/s | **662–707+ p/s** |
| **Route 3A `mix18` + `k6_core4`** | **8.94 GiB** | 9/10 | **28/30** | **4/4 (0 simp.)** | **59.99 tok/s** | **662–707+ p/s** |
| Clean-room `Neutrino-2` + Draft v4 | 4.84 GB (5.26 GiB RSS) | 10/10 | **28/30** | 4/4 (0 simp.) | 54.74 tok/s | 356–429 p/s |

See [`MULTI_USER_SIZING_20261226.md`](MULTI_USER_SIZING_20261226.md) for the complete `B=1..8` MoE expert-union sweep (`E_active(B) ≈ E(1 - (1 - k/E)^B)`), 23K `O(1)` decode calibration, and closed-loop single-GPU sizing projections for M5 Max 128 GB and M5 Ultra 256 GB.

---

## 5. Negative Results & Future Work
- Rejected: naive 3-bit→2-bit RTN re-quantization, skipping Pass 3 (`1/10–2/10`), `block_size=12/16`, separate 3-bit draft `lm_head`, scalar `coalesced_qmv_3bit`, small-scale 60-sample LoRA, `B=8` on M5 24 GB, and Route 3B non-NAX LUT (~2× slower Prefill).
- Roadmap: **Metal 4 NAX 2-bit Grouped GEMM (`B=6..16`)** and **Multi-Node Prefix-Aware Gateway Pool**.

---

## Appendix: Raw Data & Compliance
All evaluations use Apache-2.0 upstream models (`thinkingmachines/Inkling-2-Mini`, `incoai/Inkling-2-Mini-DFlash2`) and `oMLX` v0.8.5 kernels. `FermionResearch/Neutrino-2` was measured strictly in a clean-room environment with zero training/code/weight contact. Raw JSON logs: [`dflash2_v4_ab.json`](../../benchmarks/results/dflash2_v4_ab.json), [`dflash2_v4_accuracy_30.json`](../../benchmarks/results/dflash2_v4_accuracy_30.json), [`route3a_mix18_k6c4_vpt8_acc30.json`](../../benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json), [`route3a_mix18_k6c5_acc30.json`](../../benchmarks/results/route3a_mix18_k6c5_acc30.json), [`route3a_mix18_multi_15a.json`](../../benchmarks/results/route3a_mix18_multi_15a.json), [`neutrino2_comparison.json`](../../benchmarks/results/neutrino2_comparison.json), [`route3a_concurrency_sweep.json`](../../benchmarks/results/route3a_concurrency_sweep.json), [`route3a_sweet_spot.json`](../../benchmarks/results/route3a_sweet_spot.json).
