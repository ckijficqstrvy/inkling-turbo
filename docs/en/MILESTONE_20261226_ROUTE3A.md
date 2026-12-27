# Inkling-Turbo Milestone 2: Route 3A (`mix18` + `VPT=8` 2-bit Metal Kernel) (2026-12-26)

**English** | [繁體中文](../zh-TW/MILESTONE_20261226_ROUTE3A.md) | [简体中文](../zh-CN/MILESTONE_20261226_ROUTE3A.md)

> **Baseline:** [`MILESTONE_20261226.md`](MILESTONE_20261226.md) (tag `milestone-20261226-draft-v4`, `VisualInference 3-bit` `11.08 GiB` + `k5_core3` + Draft v4 + 64K shortlist)
> **Cloud Cost:** Google Colab L4 single run `~1.1 CU` (`delete_runtime` completed; `0` active runtimes), derived 100% from Apache-2.0 `thinkingmachines/Inkling-2-Mini`.

---

## 1. Key Technical Breakthroughs

1. **48-Visit Loop-Aware Bilingual GPTQ+AWQ Quantization (`colab/quantize_route3a_gptq.py`):**
   - Collected exact `w13` `[2304, 2304]` Hessians across all 24 physical layers (naturally accumulating 3× visits across the recurrent core) plus independent `[1152, 1152]` `down_proj` Hessians for all 3,072 routed experts on 256 decontaminated bilingual sequences (40% Taiwan zh-TW / thinking / Agent JSON, 30% Python, 20% Math, 10% English).
   - Combined 9-step BF16-scale group clipping (AWQ grid search) with 8-expert batched Cholesky GPTQ compensation, packed bit-exact (`0.0` diff) to MLX `affine bits=2, group_size=64`.
   - Validation KL vs NVFP4 teacher dropped by half: naive `2-bit RTN` collapsed to `KL=0.3936 / Top1=80.90%`, while `all24_2bit_gptq` achieved **`KL=0.2028 / Top1=87.13%`**.
   - **Recurrent Exit Sensitivity Discovery:** The 6 late core layers (**`[10, 13, 14, 15, 16, 17]`**) amplified quantization error across 3 loop passes (`down_proj` rel MSE `0.076–0.090` vs `0.049–0.065` elsewhere). Keeping those 6 layers at 3-bit yields **`mix18` (`8.94 GiB`, `-2.14 GiB` vs 3-bit)**.
2. **Zero-Tail `uint16_t` `VPT=8` 2-bit Metal Kernel (`src/inkling_turbo/kernels/moe_verify.py`):**
   - Replaced the underutilized `VPT=16 (BLOCK=512)` 2-bit path (50%–75% idle SIMD tail lanes on `K=2304/1152`) with `_b2_gs64_vpt8_kernel` (`BLOCK=256`, zero tail waste, vectorized `uint16_t` loads).
   - On M5 `M=8, k=8`, single-layer `gate_up` sped up **1.37×** (`1.207 → 0.879 ms`) and `down_proj` **1.66×** (`0.899 → 0.541 ms`), saving **`33 ms` per 48-visit verify step**.

---

## 2. End-to-End Comparison (Apple M5 24 GB)

### Single-User Pareto (Draft v4 + 64K Bilingual Shortlist)

| Model & Routing | Weights | 10-Item | **30-Item Extended** | zh-TW Strict (`Z01–Z04`) | 30-Item Mean | 8-Scen Mean |
|---|---:|---:|---:|---:|---:|---:|
| **Milestone 1: `3-bit` + `k5_core3`** | `11.08 GiB` | `10/10` | `24/30` (80.0%) | `2/4` (4 simp. leaks) | `62.59 tok/s` | `57.26 tok/s` |
| Route 3A `all2bit` + `k8` | **`8.23 GiB`** | `10/10` | `25/30` (83.3%) | **`4/4` (0 simp.)** | `~42 tok/s` | — |
| Route 3A `all2bit` + `k6_core4` | **`8.23 GiB`** | — | `26/30` (86.7%) | **`4/4` (0 simp.)** | `59.58 tok/s` | — |
| Route 3A `mix18` + `k8` | `8.94 GiB` | `10/10` | `26–27/30` | **`4/4` (0 simp.)** | `43.21 tok/s` | — |
| **Route 3A `mix18` + `k6_core5` (10/10 option)** | **`8.94 GiB`** | **`10/10`** | **`27/30` (90.0%)** | **`4/4` (0 simp.)** | **`53.17 tok/s`** | `50.37 tok/s` (`code 92.3`) |
| **Route 3A `mix18` + `k6_core4` (Active Default)** | **`8.94 GiB`** | `9/10` | **`28/30` (93.3%)** | **`4/4` (0 simp.)** | **`59.99 tok/s`** | `53.02 tok/s` (`τ=3.614`) |

### Multi-User Stress Test (`multi_user` Mode)

| Metric | Milestone 1 (`3-bit` + `k5_core3`) | **Milestone 2 (`mix18` + `k6_core5`)** | Delta |
|---|---:|---:|---|
| **Peak Metal Memory** | `14.546 GiB` | **`13.060 GiB`** | **`-1.49 GiB`** |
| **4-Agent `thundering_herd` Wall** | `12.36 s` | **`9.47 s`** | **`1.31×` faster** |
| **4-Agent `thundering_herd` Agg. Throughput** | `25.89 tok/s` | **`33.16 tok/s`** | **`+28.1%`** |
| **4-Agent `thundering_herd` TTFT p50** | `7,507 ms` | **`4,408 ms`** | **`1.70×` lower** |
| **4-Agent `multi_turn` TTFT p50 / Success** | `1,083 ms` / `7/8` | **`986 ms` / `8/8` (100%)** | Sub-second & 100% |
| **15-Agent `thundering_herd` Success / TTFT p50** | `14/15` / `6,977 ms` | **`15/15` (100%) / `6,627 ms`** | 33,600 prefix tok hit |
| **15-Agent `chaos` Cleanup** | `13/13` 0 zombies | **`13/13` (100%) 0 zombies** | Zero leaks |
