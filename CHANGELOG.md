# Changelog

All notable changes to **Inkling-Turbo** will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-28 (Security Hardening & Compliance)

### Security
- **Control Daemon (`127.0.0.1:18088`) per-launch Bearer Token authentication:** `ControlDaemonState` now generates a cryptographically random 32-byte `control_token` stored atomically in `0600` `logs/daemon.state.json`. Every control endpoint (`GET`, `POST`, and SSE `/api/agent/events`) except `/api/ping` requires `Authorization: Bearer <token>` (`hmac.compare_digest`), in addition to `X-Inkling-GUI: 1` on mutating `POST` routes. `Inkling Turbo Console.app` (`DaemonClient.swift`, `AgentStore.swift`) automatically loads and refreshes the token on `401`.
- **SSRF redirect & IP hardening (`agent/security.py`, `agent/runtime.py`, `agent/mcp.py`):**
  - `web_fetch` now uses `_SafePublicRedirectHandler` (`safe_urlopen_public`) to re-validate every HTTP redirect hop (max 5 hops) against public-IP SSRF rules, closing `302 -> 127.0.0.1` bypasses.
  - `is_public_http_url()` explicitly blocks CGNAT (`100.64.0.0/10`) and IPv4-mapped IPv6 (`::ffff:127.0.0.1`).
  - MCP Streamable HTTP (`_rpc_http`) now restricts URLs and redirects strictly to `http`/`https` schemes (blocking `file://` and non-HTTP schemes).
- **Agent Safety Boundary fixes (`agent/safety.py`):**
  - Removed `pytest` / `.venv/bin/pytest` from the `LOW` auto-allow read-only whitelist (elevated to `MEDIUM` approval).
  - Blocked mutating/exec `find` flags (`-execdir`, `-okdir`, `-fprint`, `-fprint0`, `-fprintf`, `-fls`) and `sed` file-write/exec flags (`w`, `e`, `-f`) in read-only checks.
  - Added `is_sensitive_read_path()` and sandbox boundary checks to `search_text` and `list_directory` (blocking scans of `~/.ssh`, `~/.aws`, `~/.gnupg`, `.env`, `server-config.json`).
  - Replaced raw substring matching for locked paths in `run_command` with boundary-aware matching plus `shlex` path-token expansion (`$HOME` / `~` / relative paths), also eliminating false positives on `.venv/bin/*`.
- **Gateway CORS hardening (`gateway.py`, `async_gateway.py`):** Unauthenticated mode (`api_key` and `api_keys` empty) now omits `Access-Control-Allow-Origin` by default to prevent arbitrary websites from driving the local GPU from a browser; added `cors_allowed_origins` config list for explicit allowlisting.
- **Private `0700` disk KV offload directory (`engine_server.py`, `agent/security.py`):** Replaced predictable `/tmp/inkling-turbo-kv-offload` with `resolve_secure_kv_offload_dir()` (default `~/Library/Caches/inkling-turbo/kv-offload`, overridable via `INKLING_KV_OFFLOAD_DIR`), enforcing `0700`, non-symlink, and current-UID ownership checks.
- **Vision decompression-bomb guard (`vision.py`):** Added `MAX_IMAGE_PIXELS = 50_000_000` validation before pixel buffer allocation in both Pillow and macOS ImageIO fallback decoders.
- **Colab script safe defaults (`colab/dflash2_zhtw_finetune.py`):** Defaulted trainer checkpoint resume to `torch.load(..., weights_only=True)` (opt-in `--allow-unsafe-resume` for trusted local pickle fallback), made `trust_remote_code` opt-in via `--trust-remote-code`, and added `--teacher-revision` for commit SHA pinning.
- **Test hygiene:** Replaced an accidental local test key in `tests/test_agent_workbench.py` with a clearly synthetic placeholder (`ink-TEST...`) and expanded security regression tests in `tests/test_agent_workbench.py` and `tests/test_server_gateway.py`.

### Removed
- Removed third-party `skills/genoffice/SKILL.md` from the Apache-2.0 repository for clean licensing hygiene.

### Documentation
- Updated `SECURITY.md` with Control Daemon token auth, CORS policy, SSRF redirect protection, private `0700` KV offload paths, and explicit positioning of Layer 1 shell checks as defense-in-depth rather than an OS-level sandbox.
- Updated trilingual Progress Ledgers (`docs/{en,zh-TW,zh-CN}/PROGRESS_LEDGER.md`).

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
