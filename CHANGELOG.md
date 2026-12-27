# Changelog

All notable changes to **Inkling-Turbo** will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-27 (Open-Source Readiness Draft)

### Added
- **Dedicated Apple Silicon MLX / Metal 4 inference engine** for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, 26.4B-A3.4B Looped MoE, 48 logical layer visits).
- **Custom Metal 4 fused kernel suite** (`src/inkling_turbo/kernels/`): ShortConv/QKV/RoPE fusion, 1-pass Ring & Global attention, `depth_mix` / `attention_residual` / `message_gates`, M5 NAX segmented MoE with softcapped SwiGLU epilogue (adapted from Apache-2.0 `oMLX` v0.8.5), verify-block L2 expert-ordered QMV, and zero-tail `uint16_t` `VPT=8` 2-bit `gs=64` kernel.
- **Route 3A bilingual GPTQ+AWQ mixed 2/3-bit quantization pipeline** (`mix18`: 18 layers 2-bit + 6 loop-sensitive core layers 3-bit, `8.94 GiB` weights, `28/30` extended accuracy with `k6_core4` or `10/10` + `27/30` with `k6_core5`).
- **Stage 1 & 2 lossless Traditional Chinese speculative decoding**: 65,536 hybrid empirical-bilingual draft shortlist (`shortlist.py`, full 200,058 verifier preserved) and Colab L4 4-bit QAT Draft v4 distillation pipeline (`colab/dflash2_zhtw_finetune.py`).
- **256K Hybrid Paged KV Pool & Multi-User Continuous Batching Engine**: FWHT-128 rotated `k8v4` Global KV (`3.35 GiB` per 256K active user), Quest 64-token page-level Top-K sparse attention, 0-Copy Radix Prefix Tree, optional SSD L2 offload, and zero-zombie disconnect cancellation (`async_gateway.py`, `scheduler.py`, `paged_cache.py`, `hardware_profile.py`).
- **Route A automatic difficulty-aware reasoning effort router** (`effort_router.py`) with English, Traditional Chinese, and Simplified Chinese triggers, tool-mode `low` floor, failure escalation, and monotonic SHA-256 LRU `StickyEffortCache`.
- **Multi-protocol API Gateway** (`:11435`): OpenAI-compatible (`/v1/*`), Anthropic-compatible (`/v1/messages`), Ollama-compatible (`/api/*`), `/props`, `/health`, and Prometheus `/metrics`, plus built-in Agent Workbench with MCP, Skills, DLP, SSRF protection, and macOS Safety Boundary.
- **Native SwiftUI macOS 14+ Console App** (`app/InklingTurboConsole/`) with **progressive disclosure settings redesign** (`EngineConfigView`, `GatewayView`) and **full trilingual UI** (`System` / `English` / `繁體中文` / `简体中文`).
- **Trilingual documentation** (`README.md`, `README.zh-TW.md`, `README.zh-CN.md`, `docs/en/`, `docs/zh-TW/`, `docs/zh-CN/`), Apache-2.0 `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue/PR templates, and CPU-only CI workflow.
- **Local draft Model Cards** under `docs/release/` for future optional publication of `mix18` and Draft v4 weights.
