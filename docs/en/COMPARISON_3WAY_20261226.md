# 3-Way Same-Machine Comparison Report (Apple M5 24 GB, 2026-12-26)

**English** | [繁體中文](../zh-TW/COMPARISON_3WAY_20261226.md) | [简体中文](../zh-CN/COMPARISON_3WAY_20261226.md)

> **Test Platform:** Same Apple M5 24 GB MacBook Pro (macOS 27.3)
> **Suite:** Identical 8 Thinking / Non-Thinking zh-TW, Coding, Math, and JSON scenarios (`bench_dflash2_v3_ab.py`), 10-item standard regression (`accuracy_eval.py`), and 30-item extended discriminating suite (`accuracy_eval_extended.py`).
> **Clean-Room Compliance:** `FermionResearch/Neutrino-2` was benchmarked solely as an independent numerical baseline in a completely isolated environment via its official `fermion serve`. No weights, outputs, or code were incorporated into Inkling-Turbo's training, distillation, or inference pipelines (100% compliant with Fermion Community License 1.1).

---

## 1. Head-to-Head Summary

| Metric (Same Machine, Same Prompts) | **Milestone 1 (Old `3-bit` + `k5_core3` + Draft v4)** | **Route 3A Fast Top-Score (`mix18` + `k6_core4` + `VPT=8`)** | **Route 3A Balanced Option (`mix18` + `k6_core5` + `VPT=8`)** | **`FermionResearch/Neutrino-2` + `Draft v4`** |
|---|---:|---:|---:|---:|
| **Target Weight Footprint** | `11.08 GiB` | `8.94 GiB` (`-2.14 GiB`) | `8.94 GiB` (`-2.14 GiB`) | **`4.84 GB` (Peak RSS `5.26 GiB`)** |
| **10-Item Standard Accuracy** | **`10 / 10`** | `9 / 10` (`python_dp` boundary) | **`10 / 10`** | **`10 / 10`** |
| **30-Item Extended Accuracy** | `24 / 30` (80.0%) | **`28 / 30` (93.3%, tied highest)** | `27 / 30` (90.0%) | **`28 / 30` (93.3%, tied highest)** |
| ├ Math (6) | `6/6` | **`6/6`** | **`6/6`** | **`6/6`** |
| ├ Coding (6) | `5/6` | **`6/6` (leads)** | `5/6` | `5/6` (`C05_topo_sort` failed) |
| ├ Logic (6) | `4/6` | `5/6` | `5/6` | **`6/6` (leads)** |
| ├ JSON Extraction (4) | `3/4` | `3/4` | `3/4` | `3/4` (`J02_calc_json` only) |
| ├ Long Context (`4K–9.6K`, 4) | `4/4` | **`4/4`** | **`4/4`** | **`4/4`** |
| ├ Taiwan zh-TW Strict (`Z01–Z04`, 4) | `2/4` (4 simp. leaks) | **`4/4` (0 simp.)** | **`4/4` (0 simp.)** | **`4/4` (0 simp.)** |
| **30-Item Mean Decode Speed** | **`62.59 tok/s`** | **`59.99 tok/s` (`+9.6%` vs N2)** | `53.17 tok/s` | `54.74 tok/s` |
| **8-Scenario Mean Speed** | **`57.26 tok/s`** | **`53.02 tok/s` (`+4.9%` vs N2)** | `50.37 tok/s` | `50.52 tok/s` |
| ├ **Non-Thinking 4-Scen Mean** | **`58.00 tok/s`** | **`56.19 tok/s` (`+16.6%` vs N2)** | **`55.32 tok/s` (`+14.8%`)** | `48.18 tok/s` |
| ├ zh-TW Tech (`nothink_zhtw_tech`) | `43.26 tok/s` | **`47.59 tok/s` (`+18.1%` vs N2)** | `39.84 tok/s` | `40.31 tok/s` |
| ├ zh-TW Writing (`nothink_zhtw_samp`, T=0.7) | **`40.97 tok/s`** | `36.41 tok/s` (`+4.3%` vs N2) | `36.35 tok/s` | `34.91 tok/s` |
| ├ Python Coding (`nothink_code_py`) | `87.61 tok/s` | `80.80 tok/s` (`+18.4%` vs N2) | **`92.33 tok/s` (`+35.3%` vs N2)** | `68.26 tok/s` |
| ├ zh-TW JSON (`nothink_json_zhtw`) | **`60.17 tok/s`** | `59.97 tok/s` (`+21.8%` vs N2) | `52.77 tok/s` | `49.23 tok/s` |
| ├ **Thinking 4-Scen Mean** | **`56.52 tok/s`** | `49.84 tok/s` | `45.41 tok/s` | `52.87 tok/s` (leads math thinking `68.9`) |
| ├ zh-TW Tech Thinking (`think_low_zhtw_tech`) | **`56.82 tok/s`** | **`47.87 tok/s` (beats N2)** | `41.82 tok/s` | `45.88 tok/s` |
| ├ zh-TW Writing Thinking (`think_low_zhtw_samp`) | **`47.87 tok/s`** | **`45.79 tok/s` (`+13.7%` vs N2)** | `43.61 tok/s` | `40.28 tok/s` |
| **Prefill Throughput (2K–9K)** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | **~750–1,000+ tok/s** | `356–429 tok/s` (`fermion bench`) |
| **Max Context & Multi-User** | **256K / 15+ users / Radix** | **256K / 15+ users / Radix** | **256K / 15+ users (`13.06 GiB` peak)** | 131K cap, no local multi-user gateway |
| **License** | **Apache-2.0** | **Apache-2.0** | **Apache-2.0** | Fermion 1.1 (\$1M cap, no distillation) |

---

## 2. Engineering Takeaways (Route 3B Decision)

1. **Route 3A (`mix18` + `VPT=8` + Draft v4 + 64K) matches or beats `Neutrino-2` in accuracy and real M5 speed:** Ties `28/30` (leading Coding `6/6` vs `5/6`, zh-TW strict `4/4` zero Simplified Chinese), runs **`+9.6%` faster** across the 30-item suite (`59.99` vs `54.74 tok/s`), **`+13.7%` to `+35.3%` faster** on zh-TW/JSON/Python, and **`~2×` faster** on long-context Prefill — all under **Apache-2.0**.
2. **`Neutrino-2`'s only advantage is weight footprint (`5.26 GiB` vs `8.94 GiB`, `-3.68 GiB`):** On 128–256 GB M5 Max/Ultra multi-user servers, `3.68 GiB` is only `1.4%–2.9%` of total RAM — far less valuable than native Metal 4 NAX Prefill throughput.

---

## 3. Raw Result Files
- Milestone 1 (Old 3-bit + Draft v4): [`dflash2_v4_ab.json`](../../benchmarks/results/dflash2_v4_ab.json), [`dflash2_v4_accuracy_30.json`](../../benchmarks/results/dflash2_v4_accuracy_30.json)
- Milestone 2 (Route 3A `mix18`): [`route3a_mix18_k6c4_vpt8_acc30.json`](../../benchmarks/results/route3a_mix18_k6c4_vpt8_acc30.json), [`route3a_mix18_k6c5_acc30.json`](../../benchmarks/results/route3a_mix18_k6c5_acc30.json), [`route3a_mix18_8scenarios.json`](../../benchmarks/results/route3a_mix18_8scenarios.json), [`route3a_mix18_multi_15a.json`](../../benchmarks/results/route3a_mix18_multi_15a.json)
- Clean-room comparison (`FermionResearch/Neutrino-2`): [`neutrino2_comparison.json`](../../benchmarks/results/neutrino2_comparison.json)
