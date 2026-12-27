# Multi-User Concurrency Sweep, Hardware Sizing Guide & Route 3B Assessment

**English** | [繁體中文](../zh-TW/MULTI_USER_SIZING_20261226.md) | [简体中文](../zh-CN/MULTI_USER_SIZING_20261226.md)

- **Date:** 2026-12-26
- **Baseline:** Route 3A `models/inkling2-mini-mlx-3a-mix18` (`8.94 GiB`) + Draft v4 + 64K shortlist + Hybrid Paged KV Pool (`k8v4` + SWA 1024 + Radix Prefix Cache)
- **Measured Hardware:** Apple M5 24 GB Unified Memory (`153 GB/s`, 10-core GPU, default macOS wired cap ~`17.8 GiB`)
- **Raw Data:** [`bench_concurrency_sweep.py`](../../benchmarks/bench_concurrency_sweep.py), [`route3a_concurrency_sweep.json`](../../benchmarks/results/route3a_concurrency_sweep.json), [`bench_sweet_spot.py`](../../benchmarks/bench_sweet_spot.py), [`route3a_sweet_spot.json`](../../benchmarks/results/route3a_sweet_spot.json)

---

## 1. Executive Conclusion: Why Route 3B (Trellis/QTIP) Was Deferred

| Dimension | Route 3A `mix18` (Production) | Route 3B (2.0–2.2 bpw Trellis/QTIP) | Winner for Max/Ultra 256K Multi-User |
|---|---:|---:|---|
| Weight Memory | **`8.94 GiB`** | `~5.8–6.2 GiB` (`-2.8 to -3.1 GiB`) | 3B minor edge (only `1.2%–2.4%` of 128–256 GB) |
| 30-Item Accuracy | **`28/30` (93.3%, zh-TW `4/4`)** | Expected `27–28/30` | Tie |
| **Long-Context Prefill (256K TTFT)** | **`662–707 tok/s` (Metal 4 NAX)** | Non-NAX LUT ref: `356–429 tok/s` (**~2× slower**) | **Route 3A decisive win** |
| **Multi-User Decode (`B=4..16`)** | Native MLX `affine 2/3-bit` | ALU contention from LUT unpacking | **Route 3A** |
| Maintenance Risk | 100% standard MLX format | Custom Trellis kernel + fork maintenance | **Route 3A decisive win** |

---

## 2. Apple M5 24 GB Measured Results (Zero OOM, Peak ≤ 13.34 GiB)

Shared `~1,920 tok` system prefix (Radix hits, 0 evictions, `339,840` tokens skipped), 80 output tokens/request:

### Simultaneous Burst (`max_batch_size=4` vs `8` vs `k6_core4`)

| `N` | `B=4, k6_core5` (agg / p50 / TTFT) | `B=8, k6_core5` (agg / p50 / TTFT) | `B=4, k6_core4` (agg / p50 / TTFT) | Peak Metal |
|---:|---:|---:|---:|---:|
| **1** | `24.98` / **`29.97`** / `0.57s` | — | `25.82` / **`30.69`** / `0.52s` | `12.03 GiB` |
| **4** | `41.08` / **`13.26`** / `1.79s` | `45.52` / **`14.72`** / `1.63s` | **`48.92`** / **`15.52`** / `1.41s` | `12.67–13.33 GiB` |
| **8** | **`47.00`** / **`12.69`** / `7.22s` | `40.65` / `6.39` / `3.14s` | **`48.90`** / **`13.31`** / `7.01s` | `12.84–13.34 GiB` |
| **15** | `44.78` / `12.25` / `9.20s` | `46.99` / `6.39` / `4.93s` | **`47.97`** / **`13.10`** / `8.44s` | `12.84–13.34 GiB` |

### 23K Long-Context Calibration (`O(1)` Decode Verified)

| Prompt Length | Uncached Prefill | TTFT | Single-User Decode | Added KV Pages (64 tok/page) | Peak Metal |
|---:|---:|---:|---:|---:|---:|
| **5,793 tok** | **`706.6 tok/s`** | `8.20 s` | `23.64 tok/s` | `91` (`72.5 MiB`) | `13.18 GiB` |
| **11,489 tok** | **`699.5 tok/s`** | `16.42 s` | `21.89 tok/s` | `179` (`142.6 MiB`) | `13.22 GiB` |
| **22,881 tok** | **`662.0 tok/s`** | `34.56 s` | **`23.96 tok/s`** | `357` (`284.5 MiB`) | `13.29 GiB` |

Exact footprint: `0.796875 MiB/page` (`12.75 KiB/tok`) → `3.1875 GiB` Global KV + `0.16 GiB` SWA/Conv = **`3.35 GiB` per active 256K user**.

### Per-Slot Curve (`k6_core4`, `B=1..6`) & Staggered Office Users (12s think pause)

| Slots `B` | Agg. Throughput | Per-User `p50` (`p10`) | TTFT `p50` / `p95` | Marginal Gain |
|---:|---:|---:|---:|---:|
| `1` | `26.46 tok/s` | **`31.25`** (`31.25`) | `0.50s` / `0.50s` | — |
| `2` | `35.87 tok/s` | **`20.10`** (`20.10`) | `0.49s` / `0.97s` | `+35.6%` |
| `3` | `43.52 tok/s` | **`17.50`** (`15.90`) | `0.97s` / `1.50s` | `+21.3%` |
| `4` | `48.24 tok/s` | **`15.72`** (`13.24`) | `1.57s` / `2.06s` | `+10.8%` |
| `5` | `52.86 tok/s` | **`13.05`** (`11.52`) | `1.43s` / `2.50s` | `+9.6%` |
| `6` | **`55.22 tok/s`** | **`11.12`** (`9.99`) | `1.44s` / `3.03s` | `+4.5%` |

---

## 3. Calibrated Hardware Sizing Matrix (Target: `TTFT p95 ≤ 2.0s`, `≥ 40 tok/s @ 256K`)

| Hardware (Est. BW) | Rec. `max_batch` | 256K RAM Cap (0% / 50% share) | Staggered Office (256K, 25s pause) | Staggered Office (2K–16K) | 15 Users @ 256K |
|---|---:|---:|---:|---:|---|
| **Apple M5 24 GB** (`153 GB/s` actual) | `4` | 2 / 3 users (use ≤32K) | **6 users** (`13 tok/s`) | **6–8 users** (`15–19 tok/s`) | Queueing (`10–30s`) |
| **M5 Max 128 GB** (`546–614 GB/s`) | `4` | **23 / 44 users** | **12–13 users** (`42–49 tok/s`) | **15–16 users** (`48–57 tok/s`) | `36–43 tok/s`, `p95=3.0–3.8s` |
| **M5 Ultra 96 GB** (`819+ GB/s`) | `6` | **17 / 32 users** (tight) | **14–16 users** (RAM-capped) | **15–17 users** | `62+ tok/s`, minimal cache |
| **M5 Ultra 256 GB** (`819–1,092 GB/s`) | `6` | **52 / 98 users** | **23–31 users** (`44–57 tok/s`) | **28–39 users** (`53–64 tok/s`) | **`62–92 tok/s`, `p95 ≤ 0.16s` + `125 GiB` cache** |
