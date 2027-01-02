# Inkling-Turbo Progress Ledger

**English** | [繁體中文](../zh-TW/PROGRESS_LEDGER.md) | [简体中文](../zh-CN/PROGRESS_LEDGER.md)

- **Last Updated:** 2027-01-02 (`v0.2.0+` 256K Trilogy + MoE NAX/3-bit Grouped Calibration + Multi-Conversation SSD Cache)
- **Repository Branch:** `main` (`https://github.com/ckijficqstrvy/inkling-turbo.git`)
- **Reference Hardware:** Apple M5 24 GB Unified Memory (`153 GB/s` · macOS 27.3 · Metal 4 · MLX 0.32.5)
- **Status:** **Production Ready (`v0.2.0+` Unified Auto-Turbo + 256K NAX Prefill / Sparse Verify / 24 GiB Multi-Conversation SSD Cache + 3-Layer Auto Routing + Native SwiftUI Console)**

---

## 1. Active Production Snapshot

| Component | Active Configuration / Version | Verification Status |
|---|---|---|
| **Active Target Model** | `models/inkling2-mini-mlx-3a-mix18` (18 layers GPTQ+AWQ 2-bit + 6 loop-sensitive core layers 3-bit, `8.94 GiB`) | Default **`k6_core4`** (`9/10` + `28/30` @ `59.99 tok/s`); optional `k6_core5` (`10/10` + `27/30` @ `53.17 tok/s`), tied at `37/40` |
| **Active Draft & Shortlist** | `models/inkling2-dflash2-zhtw` (Draft v4, 4-bit STE QAT, SHA256 `08008414905fb13d`) + `65,536` bilingual shortlist (`draft_max_ctx=0` unlimited through 256K; full `200,058` verifier) | `+6.63%` A/B over v3; `0.00%` accuracy loss (10-item `10/10`); thinking EN `47–77 tok/s`, zh-TW reply `41–47 tok/s`, Python `67–85 tok/s` |
| **Sparse Global KV & 256K** | FWHT-128 `k8v4` + **Dual-Channel (`A+B`) Quest 4K Decode & Sparse Verify (`L<=16`)** + 256K NAX Global Prefill + Adaptive SWA `INT8` (`3.35 GiB / 256K user`) | 32K KL **-4.76×**; 128K/250K Prefill **`5.68×`/`4.45×` faster** (`248.1`/`154.6 p/s`); 256K `L=8` verify **`7.93×` faster** (`601.9 → 75.90 ms`) |
| **Default Reasoning Router** | `default_reasoning_effort=auto` (1-Token Self-Router [`self_router.py`](../../src/inkling_turbo/self_router.py) + dynamic `k4→k5→k6` + [`uncertainty.py`](../../src/inkling_turbo/uncertainty.py)) | **`24/24` (100%)** across 8 domains @ **`75.1 tok/s`**; `50.2 MiB` FP16 prefix cache (`123–185 ms`); live `GPU K=4/5/6` Console badge |
| **Serving & Multi-Conv Cache** | `solo_turbo` / `multi_user` (continuous batching + `B=1` Draft v4 + benefit-aware Radix + default **`24 GiB` L2 SSD multi-conversation spill**, `min_offload=1024`) + `Inkling Turbo Console.app` | `multi_user` B=1 **`63.84 tok/s`**; `B=4` decode **`+5.9%`** (`114.1 agg tok/s`); 256K `A→B→A` switch **`99.99%` hit** (`7.95 s` TTFT) |
| **Backup & Regression** | `models/VisualInference--Inkling-2-Mini-MLX-3bit` (`11.08 GiB`) · `.venv/bin/pytest tests/ -q` | **`280 passed, 2 skipped, 0 failed`** · Cloud Colab: **0 running runtimes** (`~7.1 / 100 CU` cumulative) |

---

## 2. Milestone Summary

| Milestone | Key Git Tag / Commit | Core Deliverables | Verified M5 24 GB Results | Status |
|---|---|---|---|---|
| **1. Metal 4 Engine & DFlash 2** | Phase 0–5 | Ring SWA, 4-state O(1) rollback, `d4h4`, DFlash 2 block draft + Prompt Lookup + Roofline EWMA, `oMLX` NAX / `moe_verify` L2 kernels | JSON `122.15`, Code `69.65`, 9.6K Prefill `922.3 p/s`, `10/10` | **Done** |
| **2. 256K Paged KV & Multi-User** | Phase 6–10 · `58d0cec` | FWHT-128 `k8v4` paged KV, Quest 4K sparse decode, `HybridPagedKVPool`, 64-tok 0-Copy Radix Prefix Tree, `AsyncGateway` zero-zombie cancel | `3.35 GiB / 256K user`, 4-Agent TTFT **-46.6×** (`623 ms`), `0` zombies | **Done** |
| **3. Bilingual Draft v4 & Route 3A** | `milestone-20261226-draft-v4` · `milestone-20261226-route3a` · `af79a01` | 64K bilingual shortlist + 4-bit QAT Draft v4; 48-visit GPTQ+AWQ `mix18` (`8.94 GiB`) + `VPT=8` 2-bit kernel; clean-room `Neutrino-2` compare; concurrency sizing | **`28/30` (93.3%)** (`zh-TW 4/4` zero simp.), `+9.6%–35%` faster decode & `~2×` prefill vs `Neutrino-2`; M5 **6–8**, Max **12–15**, Ultra 256G **20–30** users | **Done** |
| **4. Security Hardening** | `v0.1.1` | `:18088` `0600` Bearer Token (Python + SwiftUI), SSRF/CGNAT/IPv6 + MCP HTTP guard, `safety.py` fixes, no-auth CORS lock, `0700` KV offload, Vision 50MP guard | Security/gateway `22 passed`, Vision/Colab `7 passed` | **Done** |
| **5. Unified Auto-Turbo & Console** | `v0.2.0` | Grouped 2-bit `VPT=8`, `multi_user` B=1 Draft v4, 3-layer Auto-Intelligence (1-Token Self-Router + dynamic `k4→k5→k6` + `UncertaintyEscalator`), adaptive SWA `INT8`, `ModelBackend` (`Inkling2`/`Qwen3-MoE`/`gpt-oss`), redesigned SwiftUI Console (`⌘K`, Autopilot) | 8-domain **`24/24` @ `75.1 tok/s`**, `multi_user` B=1 **`63.84 tok/s`** | **Done** |
| **6. Dual-Channel Sparse KV** | `5c21886` | Upgraded solo & batched paged Quest 4K scoring to Dual-Channel A (upper bound) + B (box midpoint centroid) with heterogeneous-batch deduplication (`-1e20 > -1e30`) | 32K KL **-4.76×** (`0.2006 → 0.0421`), Top-1 `95.8%`, `0 B` extra RAM, 256K `32.43 tok/s`, `247 passed` | **Done** |
| **7. MoE Calibration & 256K Trilogy** | `2027-01-02` | Grouped 3-bit `VPT=8` kernel + M5 NAX `>=64` dispatch calibration + benefit-aware Radix eviction; 256K NAX Global Prefill (per-layer eval guard + last-2047-tok draft capture); 256K Dual-Channel Sparse Paged Verify (`L<=16`) + `draft_max_ctx=0`; default `24 GiB` multi-conversation SSD terminal spill (`INT8`-portable, `min_offload=1024`) | Short/med Prefill **`+66%–229%`**, 128K/250K Prefill **`5.68×`/`4.45×`**, 256K `L=8` verify **`7.93×`**, 256K `A→B→A` **`99.99%` hit**, `10/10`, `280 passed` | **Done** |

---

## 3. Decision Register

1. **D1 — Adopt Route 3A `mix18`; defer Route 3B (Trellis/QTIP):** `mix18` ties `Neutrino-2` (`28/30`), runs `+14%–35%` faster on zh-TW/JSON/Coding, and uses native MLX `affine 2/3-bit` on Metal 4 NAX (`662–707` vs non-NAX LUT `356–429 tok/s` Prefill).
2. **D2 — Cap decode slots (`B=4` M5/Max, `B=6` Ultra) + default `k6_core4`:** `B=8` doubles 128-expert union and halves per-user speed (`12.7 → 6.4 tok/s`); `k6_core4` beats `k6_core5` by `+19%–28.5%` in multi-user throughput while scoring `28/30`.
3. **D3 — Prefer M5 Ultra 256 GB over 96 GB for 15×256K teams:** 15 unshared 256K users need `50.2 GiB` KV + `8.94 GiB` weights; 96 GB crowds the `~71 GiB` wired cap while 256 GB keeps `125 GiB` for Radix caching (`62–92 tok/s`, `TTFT p95 ≤ 0.16s`).
4. **D4 — Default to `default_reasoning_effort=auto` (3-layer self-routing + dynamic `k4→k5→k6`):** Eliminates wasted thinking tokens on simple prompts (`1.63×` faster / `-54%` tokens on everyday chats) while escalating hard prompts automatically without restart or extra RAM.
5. **D5 — HorizonKV evaluation, `Qwen4-35B-A3B` sizing, and tree-verify ROI (2026-12-30):**
   - **Adopted:** Zero-cost Dual-Channel A+B scoring (`5c21886`).
   - **Deferred (opt-in if >256K needed):** Active NVMe cold-page paging (`pread + F_NOCACHE`) verified viable on M5 24 GB (`1M` GPU KV `12.25 GiB → 536 MiB`, `23.4×`, est. `28.8 tok/s` @ `ri=16`), held until actual >256K Mac workload demand.
   - **Rejected on 24 GB Mac:** Replacing `Inkling-2-Mini` with `Qwen4-35B-A3B` (4/3-bit exceed 24 GB; only `2bit-24GB` fits at `13.6 GiB` resident without DFlash2/MTP) and writing 48-visit Fused Metal Tree Verify (high maintenance for modest `+5–10%` zh-TW gain when zh-TW already runs `41–47 tok/s` / `44–63 chars/s` on `153 GB/s` M5).
6. **D6 — Basalt Evaluation & 256K Optimization Trilogy (2027-01-02):**
   - **Adopted (Round 1 — Lossless MoE & Radix Speedups):** Added `gather_qmm_grouped_b3` (`m<=4` 3-bit `VPT=8` expert-grouped kernel), calibrated M5 Metal 4 NAX MoE thresholds (`grouped_b2>=8`, `grouped_b3>=12`, `NAX>=64`; non-NAX keeps `4*num_experts`), and upgraded Radix/checkpoint eviction to benefit-aware retention (`hit_count` + depth + anchor bonus). Short/medium prompt prefill accelerated **`+65.9%–228.8%`**, `B=4` decode rose **`+5.9%`**, Peak Metal stayed unchanged, and 10-item accuracy held **`10/10`**.
   - **Adopted (Round 2 — 256K Trilogy):** (1) Unlocked 256K Metal 4 NAX Global Prefill on `>=20 GB` Apple Silicon with per-Global-visit `mx.eval` memory guard and last-`2,047`-token chunked-prefill draft capture — speeding 128K/250K Prefill **`5.68×`/`4.45×`** (`248.1`/`154.6 p/s`, Peak `14.30`/`15.25 GiB`); (2) Added `paged_verify_attention_k8v4_sparse_gated` (`B=1, 1<=L<=16`) and defaulted `draft_max_ctx=0` (Unlimited), cutting 256K `L=8` verify latency **`7.93×`** (`601.9 → 75.90 ms`, Peak `12.95 GiB`); (3) Enabled default `24 GiB` multi-conversation SSD spill (`disk_min_offload_tokens=1024`, inspired by `Qwen4-35B-A3B-turbo` `08a2cf3`) with non-64-aligned `TerminalSnapshot`, in-flight `_pending` read-through, portable `bf16_pair` SWA serialization (`int8` & `bf16`), and SSD-vs-RAM longest-prefix selection — verified **`99.99%`** hit (`262,125/262,145`) and `7.95 s` TTFT on 256K `A→B→A` switch.
   - **Empirically Rejected:** (1) **`B=2..4` Multi-Slot Batched DFlash 2 Verify** regressed **`-15.0%` to `-43.7%`** vs 1-tok continuous batching on real `mix18 + Draft v4` (M5 `153 GB/s`) due to 128-expert union expansion + per-slot draft/rollback overhead; reverted cleanly. (2) **Per-Expert Same-Layer 2/3-bit Split Dispatch** regressed **`-14.2%`** (`B=1` 1-tok) and **`-2.4%`** (`B=2 L=8`) from dual-launch + split/concat overhead; halted before quantization.

---

## 4. Roadmap

1. **5-Minute New-Hardware Verification:** Run `.venv/bin/python benchmarks/bench_sweet_spot.py` on M5 Max 128 GB / M5 Ultra 256 GB to validate real bandwidth against `hardware_profile.py`.
2. **Metal 4 NAX 2-bit Grouped GEMM (`B=6..16`):** Merge shared-expert reads across concurrent slots without altering weights — projected `+30%–50%` multi-user throughput on M5 Max/Ultra.
3. **Optional 512K–1M Active NVMe Cold-Page Paging (`--kv-nvme-paging`):** Build on the verified `pread + F_NOCACHE` + Dual-Channel index prototype if >256K single-user sessions on 24 GB Macs become a priority.
4. **Multi-Node Prefix-Aware Gateway Pool:** Extend `async_gateway.py` with prefix-aware routing across multiple Mac Studio nodes for teams >25–30 users.
