# Inkling-Turbo

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20macOS%2014%2B-black.svg)](#hardware-support-matrix)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB.svg)](pyproject.toml)

A specialized **Apple Silicon Metal/MLX inference engine**, bilingual **mixed 2/3-bit quantization pipeline**, **Traditional Chinese lossless speculative decoding suite**, **256K multi-user continuous batching gateway**, and **native SwiftUI macOS console** built from first principles for **Inkling-2-Mini (`inkling2_loop`: 26.4B-A3.4B Looped MoE)**.

> [!TIP]
> **Key Highlights (Verified on Apple M5 24 GB · macOS 27.3 · Metal 4 MPP · MLX 0.32.5)**
> - **Route 3A `mix18` (8.94 GiB) + Zero-Tail `VPT=8` 2-bit Metal Kernel + Draft v4 (4-bit QAT + 64K Bilingual Shortlist):** Active default **`k6_core4`** hits **`28/30` (93.3%)** on the extended accuracy suite (**Taiwan Traditional Chinese `4/4` with zero Simplified Chinese leakage**, Coding `6/6`, Math `6/6`, Long Context `4/4`) at **`59.99 tok/s`** mean decode (`k6_core5` option hits `10/10` standard + `27/30` extended at `53.17 tok/s`; both tie at `37/40`).
> - **Automatic Difficulty Effort Router (Route A):** Zero-MLX [`effort_router.py`](src/inkling_turbo/effort_router.py) routes `none` / `low` / `medium` / `high` across English, Traditional Chinese, and Simplified Chinese prompts with a tool-mode `low` floor, failure escalation, and monotonic SHA-256 LRU `StickyEffortCache` — **`1.63×` faster** (`16.95s → 10.39s`, **-54% tokens**) on everyday short chats.
> - **Clean-Room 3-Way Comparison (vs `FermionResearch/Neutrino-2`):** Ties **`28/30`** accuracy, runs **`+9.6%` faster** mean decode (`+14%` to `+35%` faster on zh-TW/JSON/Python), and delivers **`~2×` faster long-context Prefill** (`662–707` vs `356–429 tok/s`), while offering **256K context, multi-user batching, and 100% Apache-2.0 licensing**.
> - **256K Multi-User Serving:** Hybrid Paged KV Pool (SWA 1024 + FWHT-128 `k8v4` + Quest 4K sparse, **`3.35 GiB` per 256K active user**) + 64-tok 0-Copy Radix Prefix Tree. One M5 24 GB handles **20 concurrent agents (40/40 `200 OK`, Peak `12.84 GiB`, zero OOM)**, with an interactive sweet spot of **6–8 users** (calibrated projections: **12–15 users** on M5 Max 128 GB, **20–30 users @ 44–92 tok/s** on M5 Ultra 256 GB).

---

## Documentation Index

| Document | English | 繁體中文 | 简体中文 |
|---|---|---|---|
| **Full Technical Paper** | [`docs/en/PAPER_INKLING_TURBO_2026.md`](docs/en/PAPER_INKLING_TURBO_2026.md) | [`docs/zh-TW/PAPER_INKLING_TURBO_2026.md`](docs/zh-TW/PAPER_INKLING_TURBO_2026.md) | [`docs/zh-CN/PAPER_INKLING_TURBO_2026.md`](docs/zh-CN/PAPER_INKLING_TURBO_2026.md) |
| **Progress Ledger** | [`docs/en/PROGRESS_LEDGER.md`](docs/en/PROGRESS_LEDGER.md) | [`docs/zh-TW/PROGRESS_LEDGER.md`](docs/zh-TW/PROGRESS_LEDGER.md) | [`docs/zh-CN/PROGRESS_LEDGER.md`](docs/zh-CN/PROGRESS_LEDGER.md) |
| **Milestone 1 (Multi-User + Draft v4)** | [`docs/en/MILESTONE_20261226.md`](docs/en/MILESTONE_20261226.md) | [`docs/zh-TW/MILESTONE_20261226.md`](docs/zh-TW/MILESTONE_20261226.md) | [`docs/zh-CN/MILESTONE_20261226.md`](docs/zh-CN/MILESTONE_20261226.md) |
| **Milestone 2 (Route 3A `mix18` + `VPT=8`)** | [`docs/en/MILESTONE_20261226_ROUTE3A.md`](docs/en/MILESTONE_20261226_ROUTE3A.md) | [`docs/zh-TW/MILESTONE_20261226_ROUTE3A.md`](docs/zh-TW/MILESTONE_20261226_ROUTE3A.md) | [`docs/zh-CN/MILESTONE_20261226_ROUTE3A.md`](docs/zh-CN/MILESTONE_20261226_ROUTE3A.md) |
| **3-Way Comparison (vs Neutrino-2)** | [`docs/en/COMPARISON_3WAY_20261226.md`](docs/en/COMPARISON_3WAY_20261226.md) | [`docs/zh-TW/COMPARISON_3WAY_20261226.md`](docs/zh-TW/COMPARISON_3WAY_20261226.md) | [`docs/zh-CN/COMPARISON_3WAY_20261226.md`](docs/zh-CN/COMPARISON_3WAY_20261226.md) |
| **Multi-User Sizing & Hardware Guide** | [`docs/en/MULTI_USER_SIZING_20261226.md`](docs/en/MULTI_USER_SIZING_20261226.md) | [`docs/zh-TW/MULTI_USER_SIZING_20261226.md`](docs/zh-TW/MULTI_USER_SIZING_20261226.md) | [`docs/zh-CN/MULTI_USER_SIZING_20261226.md`](docs/zh-CN/MULTI_USER_SIZING_20261226.md) |
| **Release Model Cards (Local Drafts)** | [`docs/release/README.md`](docs/release/README.md) | Included summaries | Included summaries |

---

## Model Scope & Known Limitations

- **Specialized Model Scope:** Inkling-Turbo is built specifically for **`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)** — 24 physical layers expanded to 48 logical visits (6 Prelude + 12 × 3 Recurrent Core + 6 Coda), 128 routed experts, 40 SWA (`W=1024`) + 8 Global visits, 4-tap `sconv`, and `attn_res`. It is **not** a general-purpose multi-model inference engine.
- **Known Limitations:**
  1. **MLX internal header dependency:** Custom NAX Metal kernels reference MLX internal headers (such as `steel/gemm/nax.h`). Major MLX upgrades may require updating kernel bindings.
  2. **No `B=6..16` Grouped GEMM yet:** Multi-user MoE decoding currently dispatches per-pair `gather_qmv` kernels rather than merging shared-expert weights across simultaneous slots. Adding Metal 4 NAX 2-bit Grouped GEMM is the top roadmap item for M5 Max/Ultra.
  3. **Heuristic Auto Effort Router:** `effort_router.py` uses fast deterministic rules rather than a learned classifier. Edge-case prompts may occasionally over- or under-allocate reasoning effort (each reply displays a pill badge in the console for transparency).
  4. **Sticky effort upgrade cost:** Because `chat_template.jinja` places `Thinking effort level:` before the first non-system turn, escalating effort mid-conversation recomputes one prefill pass.

---

## Hardware Support Matrix

| Platform | Status | Backend Path | Notes |
|---|---|---|---|
| **Apple M5 (24 GB+ Unified Memory)** | **Verified** | Full Metal 4 MPP / NAX (`band_attention_nax`, `moe_nax`, `VPT=8` 2-bit, FWHT-128 `k8v4`) | Benchmarked on macOS 27.3, MLX 0.32.5, `153 GB/s` bandwidth |
| **Apple M1 / M2 / M3 / M4** | **Theoretical fallback (Untested)** | Automatic fallback via `nax_available()` to `scaled_dot_product_attention`, native `gather_qmm`, and non-NAX decode paths | Community verification reports welcome via GitHub Issues |
| **Intel Mac / Linux / Windows** | **Inference Not Supported** | CPU-only Python components (gateway, router, safety boundary, config tests) only | Tested in GitHub Actions CPU CI; local MLX inference requires Apple Silicon |

---

## System Architecture

```mermaid
flowchart TD
    Clients["OpenAI / Anthropic / Ollama Compatible Clients (incl. Magpie, Cline, Cursor, Claude Code, Open WebUI)"] --> GW["AsyncGateway (Zero-MLX, Multi-Protocol, Zero-Zombie Cancel)"]
    GW --> Mode{"Master Serving Switch"}

    Mode -->|"solo_turbo (B=1)"| Solo["Solo Turbo Path"]
    Solo --> Draft["DFlash 2 Draft v4 (4-bit QAT + 64K Bilingual Shortlist)"]
    Solo --> PLookup["Zero-Compute 4->3->2-gram Prompt Lookup"]
    Solo --> Fallback["Roofline EWMA Adaptive 1-Tok Fallback"]
    Draft --> Verify["48-Visit Target Verify (L<=8, Zero-Tail VPT=8 2-bit / NAX 3-bit)"]
    PLookup --> Verify
    Verify --> Rollback["O(1) 4-State Atomic Rollback (Ring SWA / Global / sconv / attn_res)"]

    Mode -->|"multi_user (256K)"| Sched["Single-GPU Continuous Batching Scheduler + Chunked Prefill"]
    Sched --> Radix["64-tok Radix Prefix Tree (0-Copy Refcount + Boundary/Terminal Snapshots)"]
    Sched --> Pool["HybridPagedKVPool: 40x SWA Ring (W=1024) + 8x Global FWHT-128 k8v4 + Quest 4K"]
    Pool --> PagedFwd["Batched forward_paged (Metal 4 NAX band_attention_nax + k6_core4)"]
    Pool -.->|"Optional Async L2"| SSD["SSD Safetensors Prefix Offload"]
```

The control plane (native SwiftUI console app + zero-MLX Python daemon on `127.0.0.1:18088` + multi-protocol gateway on `:11435`) is strictly process-isolated from the MLX/Metal worker process. Stopping the engine terminates the worker and frees 100% of unified memory.

---

## Benchmark Results (Apple M5 24 GB)

### 1. Evolution & 3-Way Comparison (vs Clean-Room `FermionResearch/Neutrino-2`)

| Configuration | Weights | 10-Item Std | 30-Item Ext | zh-TW Strict (`Z01–Z04`) | 30-Item Mean | Non-Think 4-Scen | Prefill (2K–23K) | License |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Upstream Strata `0.1.72` (no draft) | ~11.7 GiB | Baseline | — | — | ~32.7 tok/s | 32.7 tok/s | 478 p/s | — |
| Milestone 1: Old `3-bit` + `k5_core3` + Draft v4 | 11.08 GiB | **10/10** | 24/30 (80.0%) | 2/4 (4 simp. leaks) | **62.59 tok/s** | **58.00 tok/s** | ~700–1,000 p/s | Apache-2.0 |
| **Route 3A `mix18` + `k6_core5` (10/10 option)** | **8.94 GiB** | **10/10** | 27/30 (90.0%) | **4/4 (0 simp.)** | 53.17 tok/s | 55.32 tok/s | **662–707+ p/s** | Apache-2.0 |
| **Route 3A `mix18` + `k6_core4` (Active Default)** | **8.94 GiB** | 9/10 | **28/30 (93.3%)** | **4/4 (0 simp.)** | **59.99 tok/s** | **56.19 tok/s** | **662–707+ p/s** | Apache-2.0 |
| Clean-room `FermionResearch/Neutrino-2` + Draft v4 | 4.84 GB (5.26 GiB RSS) | 10/10 | **28/30 (93.3%)** | 4/4 (0 simp.) | 54.74 tok/s | 48.18 tok/s | 356–429 p/s | Fermion 1.1 |

> *Clean-room note:* `FermionResearch/Neutrino-2` was measured numerically only in a fully isolated environment via `fermion serve`. Zero weights, outputs, prompts, or code were incorporated into Inkling-Turbo. See [`NOTICE`](NOTICE) and [`docs/en/COMPARISON_3WAY_20261226.md`](docs/en/COMPARISON_3WAY_20261226.md).

### 2. Multi-User Concurrency & Hardware Sizing (`k6_core4`, `3.35 GiB` per 256K User)

| Hardware Target | Rec. `max_batch` | Staggered Office (256K) | Staggered Office (2K–16K) | 15 Users @ 256K Projection |
|---|---:|---:|---:|---|
| **Apple M5 24 GB** (measured `153 GB/s`) | `4` | **6 users** (prefer ≤32K, `13 tok/s`) | **6–8 users** (`15–19 tok/s`, TTFT `0.5s`) | Heavy queueing (use 6–8 users) |
| **M5 Max 128 GB** (`546–614 GB/s`) | `4` | **12–13 users** (`42–49 tok/s`) | **15–16 users** (`48–57 tok/s`) | `36–43 tok/s`, `p95=3.0–3.8s` |
| **M5 Ultra 96 GB** (`819+ GB/s`) | `6` | **14–16 users** (RAM-capped at 17) | **15–17 users** | `62+ tok/s`, tight Radix cache |
| **M5 Ultra 256 GB** (`819–1,092 GB/s`) | `6` | **23–31 users** (`44–57 tok/s`) | **28–39 users** (`53–64 tok/s`) | **`62–92 tok/s`, `TTFT p95 ≤ 0.16s` + `125 GiB` cache** |

Raw JSON logs are archived under [`benchmarks/results/`](benchmarks/results/).

---

## Quick Start

> [!IMPORTANT]
> Model weights (`.safetensors`, `models/`, `data/`) are **not** bundled in this repository. By default, the CLI pulls the Apache-2.0 upstream repos (`VisualInference/Inkling-2-Mini-MLX-3bit` and `incoai/Inkling-2-Mini-DFlash2`) via `huggingface_hub`. See [`docs/release/`](docs/release/) for local draft model cards for Route 3A `mix18` and Draft v4.

### 1. Install (Apple Silicon macOS + `uv`)

```bash
git clone https://github.com/ckijficqstrvy/inkling-turbo.git
cd inkling-turbo
uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
```

Configuration precedence: **CLI flags > Shell environment (`INKLING_*`) > `.env` file > Built-in defaults**.
Set `INKLING_AGENT_LANGUAGE=auto|en|zh-TW|zh-CN` (default `auto`, follows user message language).
Extend the macOS Agent safety boundary via `INKLING_LOCKED_PATHS` or `config/safety.json`.

### 2. Inspect Hardware & Run CLI

```bash
# Show Metal device info and resolved settings
.venv/bin/inkling-turbo info

# Single prompt (Route 3A / recommended flags)
.venv/bin/inkling-turbo chat \
  --prompt "Explain why unified memory helps MoE inference on Apple Silicon." \
  --dense-bits 4 --head-bits 4 \
  --draft dflash2 --block-size 8 --draft-bits 4 --draft-head-bits 0 \
  --adaptive-draft --moe-top-k 6 --moe-core-k 4 \
  --temp 0.6 --max-tokens 256

# 5-scenario speed benchmark & 10-item accuracy evaluation
.venv/bin/inkling-turbo bench --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
.venv/bin/inkling-turbo eval  --dense-bits 4 --head-bits 4 --draft dflash2 --block-size 8 --adaptive-draft --moe-top-k 6 --moe-core-k 4
```

### 3. Build & Launch the Native SwiftUI macOS Console

Requires Xcode Command Line Tools (`xcode-select --install`) and macOS 14+:

```bash
./scripts/build_macos_app.sh
open "Inkling Turbo Console.app"
```

Or run headless (auto-starts gateway + engine):

```bash
.venv/bin/inkling-turbo serve --control-port 18088
```

- **Progressive Disclosure Settings:** Both `Engine Settings` (3 layers: everyday controls, collapsible topic cards with live summary badges, and collapsed expert zone) and `API Gateway` (2 layers) keep common options clean while preserving every tuning knob.
- **Built-in Trilingual UI:** Switch instantaneously between `System`, `English`, `繁體中文`, and `简体中文` from the sidebar footer.
- **Multi-Protocol Gateway (`:11435`):** OpenAI-compatible (`/v1/*`, incl. Magpie/Cline/Cursor/Open WebUI), Anthropic-compatible (`/v1/messages`), Ollama-compatible (`/api/*`), `/props`, `/health`, and Prometheus `/metrics`.

---

## Testing & Verification

```bash
# CPU-only unit tests (no Metal GPU or model weights required)
.venv/bin/pytest tests/test_env_config.py tests/test_effort_router.py tests/test_agent_workbench.py tests/test_server_gateway.py -q

# Full test suite (Apple Silicon with MLX)
.venv/bin/pytest tests/ -q

# Build macOS Console (release)
cd app/InklingTurboConsole && swift build -c release
```

---

## Project Layout

```text
inkling-turbo/
├── .env.example                 # Environment & model repo template
├── LICENSE / NOTICE             # Apache-2.0 & third-party attributions
├── CONTRIBUTING.md / SECURITY.md / CHANGELOG.md
├── app/InklingTurboConsole/     # Native SwiftUI macOS 14+ Console (EN / zh-TW / zh-CN)
├── benchmarks/                  # Speed, accuracy (10/30-item), 256K & concurrency sweeps
├── colab/                       # Route 3A GPTQ+AWQ quantizer & Draft v4 distillation
├── docs/                        # Trilingual docs (en/, zh-TW/, zh-CN/) & release/ model cards
├── scripts/                     # Local assembler, dataset prep & macOS .app builder
├── skills/                      # Built-in Agent Skills (SKILL.md)
├── src/inkling_turbo/           # Engine, Metal 4 kernels, scheduler, gateway, router & agent
└── tests/                       # Unit & integration tests (non-NAX auto-skip guarded)
```

---

## License & Acknowledgements

Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
Special thanks to **Thinking Machines Lab** (`thinkingmachines/Inkling-2-Mini`, Apache-2.0), **incoai** (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0), **oMLX** v0.8.5 (`jundot/oMLX`, Apache-2.0), and **Strata** (FWHT-128 `k8v4` design inspiration).
