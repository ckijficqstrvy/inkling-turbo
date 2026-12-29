# Inkling-Turbo Progress Ledger

**English** | [繁體中文](../zh-TW/PROGRESS_LEDGER.md) | [简体中文](../zh-CN/PROGRESS_LEDGER.md)

- **Last Updated:** 2026-12-30 (`v0.2.0`)
- **Repository Branch:** `main` (`https://github.com/ckijficqstrvy/inkling-turbo.git`)
- **Reference Hardware:** Apple M5 24 GB Unified Memory (`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5)
- **Status:** **Production Ready (`v0.2.0` Unified Auto-Turbo: Route 3A `mix18` + Grouped 2-bit Kernel + `multi_user` B=1 Draft v4 + 1-Token Self-Router + Dynamic `k4→k5→k6` + Redesigned SwiftUI Console)**

---

## 1. Active Production Snapshot

| Component | Active Configuration / Version | Verification Status |
|---|---|---|
| **Active Target Model** | `models/inkling2-mini-mlx-3a-mix18` (18 layers GPTQ+AWQ 2-bit + 6 core-sensitive layers 3-bit, `8.94 GiB`) | Default **`k6_core4`** (`9/10` + `28/30` @ `59.99 tok/s`); optional `k6_core5` (`10/10` + `27/30` @ `53.17 tok/s`), both tie at `37/40` |
| **Default Reasoning Router** | `default_reasoning_effort=auto` (1-Token Self-Router [`self_router.py`](../../src/inkling_turbo/self_router.py) + heuristic fallback + live [`uncertainty.py`](../../src/inkling_turbo/uncertainty.py)) | **`24/24` (100%)** across 8 domains @ **`75.1 tok/s`**; compact `50.2 MiB` FP16 prefix cache (`123–185 ms`); live `GPU K=4/5/6` pill in Console |
| **Original 3-bit Backup** | `models/VisualInference--Inkling-2-Mini-MLX-3bit` (`11.08 GiB`) | Retained for regression and comparison |
| **Active Draft Model** | `models/inkling2-dflash2-zhtw` (Stage 2 Draft v4, 4-bit STE QAT, SHA256 `08008414905fb13d`) | `+6.63%` temperature-controlled A/B over v3; Greedy bit-exact |
| **Draft Vocab Shortlist** | `shortlist_empirical.npy` (`65,536` hybrid empirical-bilingual shortlist; verifier always full `200,058`) | `0.00%` accuracy loss |
| **Dual Serving Modes** | `solo_turbo` (single-user + Draft v4) / `multi_user` (continuous batching + Hybrid Paged KV + Radix 0-Copy) | Integrated in `Inkling Turbo Console.app` |
| **Automated Regression** | `.venv/bin/pytest tests/ -q` | **`246 passed, 2 skipped, 0 failed`** |
| **Cloud Colab Ledger** | **0 running runtimes** (all deleted via `delete_runtime`) | Cumulative `~7.1 / 100 CU` (Draft v4 `~6.0` + Route 3A `~1.1`) |

---

## 2. Phase-by-Phase Progress Table (Phase 0 → Final)

| Phase | Milestone / Git Tag | Key Deliverables | Representative M5 24 GB Results | Status |
|---|---|---|---|---|
| **Phase 0–1c** | MLX Base + Metal 4 Fused Kernels + `d4h4` | Zero-copy Ring SWA, 4-state O(1) rollback, MSL fused kernels, `d4h4` quantization | zh-TW `32.6 tok/s`, JSON `35.1 tok/s`, 9.6K Prefill `556 p/s`, `10/10` | **Done** |
| **Phase 2–4B** | DFlash 2 Block Draft + `k5_core3` + Custom Kernels | 6.5× draft selector kernel, Prompt Lookup, Adaptive EWMA fallback | zh-TW `41.4`, Code `66.0`, Math `74.5`, JSON `97.5 tok/s`, `10/10` | **Done** |
| **Phase 5** | `oMLX` Lossless NAX / Verify Kernels | `moe_verify` L2 grouping, `moe_nax` + Softcapped SwiGLU, `chunk=2048` | JSON **`122.15`**, Code `69.65`, 9.6K Prefill **`922.3 p/s`**, `10/10` | **Done** |
| **Phase 6–10** | 256K `k8v4` + Quest 4K Sparse Attention | FWHT-128 `k8v4` paged KV, Quest 64-tok page Top-K, 36 GiB cache churn fix | 256K decode `O(1)` flat, `3.35 GiB / 256K user` | **Done** |
| **Multi-User** | `58d0cec` High-Concurrency Serving Engine | `HybridPagedKVPool` + Radix Prefix Tree + `AsyncGateway` + NAX paged attention + Console switch | 4-Agent `mixed_hol` TTFT **-46.6×** (`623 ms`), `0` zombies on disconnect | **Done** |
| **Stage 1** | `58d0cec` Lossless Shortlist & `M=1..16` Kernels | 64K bilingual shortlist framework, T>0 top-k stability, `M=1..16` verify kernel | `0.00%` accuracy loss; foundation for Stage 2 | **Done** |
| **Stage 2** | `3f35c84` (`milestone-20261226-draft-v4`) | Colab L4 Draft v4 (6 fixes: 4-bit QAT / Scheduled Sampling / 4-Anchor) + 64K empirical shortlist | 8-scenario **`+6.63%`**, 30-item mean **`62.59 tok/s`** (`+10.3%`), `10/10` | **Done** |
| **Route 3A** | `09e3f6c` (`milestone-20261226-route3a`) | 48-visit loop-aware bilingual GPTQ+AWQ `mix18` (`8.94 GiB`) + zero-tail `uint16_t` `VPT=8` 2-bit kernel | 30-item **`28/30` (93.3%) @ `59.99 tok/s`**; zh-TW **`4/4` zero simplified**; 15-Agent `15/15` @ `13.06 GiB` | **Done** |
| **3-Way Compare** | `9dafdfb` Clean-Room `Neutrino-2` Eval | Same-machine, same-prompt isolated eval of `FermionResearch/Neutrino-2` | `mix18` ties `28/30`, decode **`+9.6%` to `+35%`** faster, Prefill **~2×** faster | **Done** |
| **Sweet-Spot** | `b28714e` → `af79a01` Concurrency Sweep | `B=1..8` slot knee, `N=4..20` staggered load, 23K KV calibration, closed-loop simulation | M5 **6–8 users**; Max 128G **12–15**; Ultra 256G **20–30 users** | **Done** |
| **Route 3B** | 2.0–2.2 bpw Trellis/QTIP + Custom LUT Kernel | Evaluation complete | Non-NAX LUT slows 256K Prefill by ~2× — negative ROI for Max/Ultra multi-user | **Deferred** |
| **Docs & Paper** | Full Technical Paper & Ledger | `README.md`, `PROGRESS_LEDGER.md`, `PAPER_INKLING_TURBO_2026.md` | All metrics, formulas, diagrams & raw JSON aligned | **Done** |
| **Auto Router** | `5c8afd9` Auto Effort Routing & Sticky KV | Route A `effort_router.py`, `exact_effort=True` self-test fix, `StickyEffortCache` + JSONL backfill, UI pill, `k6_core4` + `auto` defaults | 6 everyday chats **`1.63×` (-54% tokens)**, 40-item **`37/40`** tie | **Done** |
| **Security `v0.1.1`** | `v0.1.1` Security Hardening & Compliance | `:18088` `0600` Bearer Token (Python + SwiftUI), SSRF redirect/CGNAT/IPv6 + MCP HTTP guard, `safety.py` fixes (`pytest`/`find`/`sed`/`search_text`/`$HOME`), no-auth CORS lock, `0700` KV offload, Vision 50MP guard, Colab safe load, removed third-party `genoffice` skill | Security & gateway suite `22 passed`, Vision/Colab `7 passed`, macOS Console rebuilt & signed | **Done** |
| **Release `v0.2.0`** | `v0.2.0` Unified Auto-Turbo, 3-Layer Auto Routing & Redesigned Console | Grouped 2-bit `VPT=8` kernel (`1.05×–1.17×`), `multi_user` B=1 paged Draft v4 (**`63.84 tok/s`**), 1-Token Model Self-Router (`50.2 MiB` FP16 prefix cache, `123–185 ms`), dynamic `k4→k5→k6` + live `UncertaintyEscalator`, adaptive SWA `INT8`, `ModelBackend` (`Inkling2`/`Qwen3-MoE`/`gpt-oss`), opt-in `L≤8` tree verify, redesigned SwiftUI Console (`⌘K` Command Palette, Hardware Autopilot, live `GPU K=4/5/6` badges), `default_reasoning_effort=auto` | 8-domain 24-item **`24/24` (100%) @ `75.1 tok/s`** (Peak `12.24 GiB`), `multi_user` B=1 **`63.84 tok/s`**, `pytest 246 passed, 2 skipped`, macOS Console rebuilt & signed | **Done** |

---

## 3. Decision Register

1. **D1 — Adopt Route 3A `mix18` for production; defer Route 3B (Trellis/QTIP):** Same-machine tests show `mix18` ties `Neutrino-2` (`28/30`), beats it by `+14%` to `+35%` in zh-TW/JSON/Coding, and uses native MLX `affine 2/3-bit` on Metal 4 NAX for `662–707 tok/s` Prefill (`~2×` faster than non-NAX LUT `356–429 tok/s`).
2. **D2 — Cap concurrent decode slots (`B=4` M5/Max, `B=6` Ultra) + recommend `k6_core4`:** `B=8` doubles active expert union on 128-expert MoE, stalling aggregate throughput and halving per-user speed (`12.7 → 6.4 tok/s`). `k6_core4` boosts multi-user throughput `+19%` to `+28.5%` over `k6_core5` while scoring `28/30`.
3. **D3 — Prefer M5 Ultra 256 GB over 96 GB for 15×256K teams:** Each 256K active user consumes `3.35 GiB` (`50.2 GiB` KV + `8.94 GiB` weights for 15 zero-share users). 96 GB hits the ~`71 GiB` wired cap with minimal Radix Prefix Cache headroom; 256 GB preserves `125 GiB` for 35–40 cached 256K workspaces (`62–92 tok/s`, `TTFT p95 ≤ 0.16s`).
4. **D4 — Default to `k6_core4` + `default_reasoning_effort=auto` + `force_reasoning_effort=false`:** On 40 items, `k6_core4` (`9/10 + 28/30`) ties `k6_core5` (`10/10 + 27/30`) at `37/40` while cutting step time `77.5 → 71.4 ms`; Route A auto routing saves 54% tokens on everyday chats while preserving Prefix KV Cache via monotonic sticky floors.

---

## 4. Roadmap

1. **5-Minute New-Hardware Verification:** Run `.venv/bin/python benchmarks/bench_sweet_spot.py` on M5 Max 128 GB / M5 Ultra 256 GB to validate real bandwidth against `hardware_profile.py`.
2. **Metal 4 NAX 2-bit Grouped GEMM (`B=6..16`):** Merge shared-expert reads across concurrent slots without altering weights — projected `+30%` to `+50%` multi-user throughput on M5 Max/Ultra.
3. **Multi-Node Prefix-Aware Gateway Pool:** Extend `async_gateway.py` with prefix-aware routing across multiple Mac Studio nodes for teams >25–30 users.
