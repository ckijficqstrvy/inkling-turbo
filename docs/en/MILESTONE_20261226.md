# Inkling-Turbo Milestone 1 Record (2026-12-26)

**English** | [繁體中文](../zh-TW/MILESTONE_20261226.md) | [简体中文](../zh-CN/MILESTONE_20261226.md)

> **Purpose:** Baseline record at Commit `18ef9bf` on Apple M5 24 GB documenting the high-concurrency multi-user serving engine, Metal 4 NAX paged attention, Stage 1 lossless optimizations, and Stage 2 Draft v4 (4-bit QAT + 64K hybrid empirical-bilingual shortlist) — serving as the reference point before Route 3A (`mix18` + `VPT=8`).

---

## 1. Snapshot

| Item | Configuration / Version | Notes |
|---|---|---|
| **Git Commit** | `main` @ `18ef9bf` | Preceded by `58d0cec` (multi-user + Stage 1), `279bf5a` / `5aaf88f` (Stage 2 pipeline) |
| **Target Model** | `VisualInference/Inkling-2-Mini-MLX-3bit` (`11.08 GiB`) | Derived from Apache-2.0 `thinkingmachines/Inkling-2-Mini` (26.4B-A3.4B Looped MoE, 48 visits) |
| **Runtime Flags** | `dense_bits=4`, `head_bits=4`, `moe_top_k=5`, `moe_core_top_k=3` | 256K `global_kv=k8v4`, `sparse_budget=4096` |
| **Draft Model** | `models/inkling2-dflash2-zhtw` (Stage 2 Draft v4, 4-bit QAT) | `989,975,616 B` (SHA256 `08008414905fb13d`), `0.16s` load / `0.416 GiB` |
| **Draft Shortlist** | `shortlist_empirical.npy` (65,536 hybrid empirical-bilingual) | Verifier always uses full `200,058` vocab (`0.00%` accuracy loss) |
| **Tests** | `pytest tests/ -q`: **`131 passed, 2 skipped, 0 failed`** | Paged KV parity, zero-zombie cancel, shortlist mapping, `M=1..16` verify |
| **Colab Cost** | 0 active runtimes | ~`5.8–6.2 CU` total across two L4 rounds |

---

## 2. Key Results

### Multi-Agent High-Concurrency Engine (Apple M5 24 GB)

| Metric | Before (4 Agents) | Milestone 1 (4 Agents) | Speedup / Delta | 15 Agents Burst |
|---|---:|---:|---:|---:|
| **Total Wall Time** | `106.03 s` | **`38.98 s`** | **2.72× faster** | `24.58 s` (`thundering_herd` `19.23 s`) |
| **`thundering_herd` Agg. Throughput** | `12.70 tok/s` | **`25.89 tok/s`** | **2.04×** | **`49.93 tok/s`** (15/15 `200 OK`) |
| **`multi_turn` Wall / Throughput** | `37.48 s` / `17.08 tok/s` | **`11.93 s` / `53.64 tok/s`** | **3.14×** | — |
| **`multi_turn` TTFT p50** | `12,169 ms` | **`1,083 ms`** | **11.2× lower** | `6,977 ms` |
| **`mixed_hol` Short-Req TTFT p50** | `29,061 ms` | **`623 ms`** | **46.6× lower** | — |
| **`chaos` Disconnect Cleanup** | `12.02 s` | **`1.36 s`** | **8.8× faster** | `5.35 s` (`0` leaks/zombies) |
| **Radix Prefix Tokens Saved** | `25,074 tok` | `25,260 tok` | Consistent hits | **`33,600 tok`** (15/15 hit) |
| **Peak Metal Memory** | `15.425 GiB` | **`14.546 GiB`** | `-0.88 GiB` | **`14.546 GiB`** (zero OOM/swap) |

### Stage 2 Draft v4 Temperature-Controlled Interleaved A/B (`dflash2_v4_ab.json`)

| Group (M5 24 GB, 8 Scenarios) | Draft v3 (200K) | Draft v4 (200K) | **Draft v4 + 64K Shortlist** | vs v3 |
|---|---:|---:|---:|---:|
| **Thinking (4 scenarios)** | `52.73 tok/s` (`τ=2.830`) | `52.55 tok/s` (`τ=2.792`) | **`56.52 tok/s` (`τ=2.922`)** | **`+7.19%`** |
| **Non-Thinking (4 scenarios)** | `54.68 tok/s` (`τ=3.555`) | `56.84 tok/s` (`τ=3.658`) | **`58.00 tok/s` (`τ=3.652`)** | **`+6.07%`** |
| **Overall Mean (8 scenarios)** | `53.70 tok/s` (`τ=3.193`) | `54.70 tok/s` (`τ=3.225`) | **`57.26 tok/s` (`τ=3.287`)** | **`+6.63%`** |

### Lossless Accuracy Verification
- **10-item standard regression:** `10/10`
- **30-item extended suite:** `24/30` (mean `62.59 tok/s`, `+10.27%` vs `56.76 tok/s`)
- **Greedy token parity:** `base == v4: True`

---

## 3. Known Limitations Driving Route 3A
- All 6 misses on the 30-item suite (including `Z02` Simplified Chinese leakage and `C03/L02/L04/J02/Z03`) originated from the 3-bit target + aggressive `k5_core3` pruning, not Draft v4.
- `FermionResearch/Neutrino-2` uses a proprietary binary format (`neutrino-2-mac.weights`, `131K` cap) under Fermion Community License 1.1 and cannot be loaded into MLX or used for distillation.
