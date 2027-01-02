# Changelog

All notable changes to **Inkling-Turbo** will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **256K Dual-Channel Sparse Paged Verify Kernel (`kernels/paged_kv.py`, `model.py`, `tests/test_paged_kv_kernels.py`):** Added `paged_verify_attention_k8v4_sparse_gated` (`B=1, 1<=L<=16` over `block_table`, reusing `full_p2`) and wired it into `Attention._call_paged` when `total_len > sparse_budget`. Cuts 256K `L=8` verify latency **7.93×** (`601.9 ms → 75.90 ms`, Peak `12.95 GiB`; 1-tok sparse `29.52 ms = 33.88 tok/s`) on Apple M5 24 GB with exact numerical parity against contiguous Dual-Channel attention (`L=4, 8`).
- **Multi-Row Grouped 3-bit `VPT=8` MoE Metal Kernel (`kernels/moe_verify.py`, `kernels/__init__.py`, `tests/test_grouped_b2_moe.py`):** Added `gather_qmm_grouped_b3` / `run_grouped_b3` (`m <= 4`, `gs=64`) with 28 bit-exact bf16/fp16 parity tests, completing grouped verify coverage across both 2-bit and 3-bit `mix18` layers.
- **256K Multi-Conversation SSD Terminal Spill (`paged_cache.py`, `tests/test_paged_cache.py`):** Extended `DiskKVOffload` to persist both aligned 64-tok `BoundarySnapshot` and non-64-aligned `TerminalSnapshot` entries (`<anchor_hex>__t<rem>__<tail_hex>`), added in-flight `_pending` read-through (zero race on fast `A→B→A` switches), portable `bf16_pair` SWA serialization supporting both `swa_kv_dtype="int8"` and `"bf16"`, a `disk_min_offload_tokens=1024` washout guard, and RAM-vs-SSD longest-prefix comparison before committing shallow RAM hits. Verified 256K non-64-aligned `A→B→A` reload at **`99.99%` hit** (`262,125/262,145`, `3,428 MiB` SSD file, async save `2.66 s`, reload TTFT `7.95 s`).

### Changed
- **256K Metal 4 NAX Global Prefill & Chunked Draft Capture (`model.py`, `scheduler.py`):** Added `_global_nax_prev_limit()` unlocking Metal 4 NAX Global Prefill through `262,144` tokens on `>= 20 GB` Apple Silicon (`65,536` on `16 GB`), guarded by a per-Global-visit `mx.eval` when `seq_len >= 16` so temporary dequantized buffers never stack across layers, and restricted chunked-prefill draft hidden capture to chunks overlapping the final `sliding_window - 1` (`2,047`) tokens (`-99.2%` capture overhead at 256K). Benchmarked on M5 24 GB: **128K Prefill `5.68×` faster** (`11,728.5 → 2,063.8 ms`, `248.1 p/s`, Peak `14.30 GiB`) and **250K Prefill `4.45×` faster** (`14,741.8 → 3,311.5 ms`, `154.6 p/s`, Peak `15.25 GiB`).
- **M5 Metal 4 NAX MoE Dispatch Calibration & Benefit-Aware Radix Eviction (`model.py`, `paged_cache.py`):** Lowered M5 NAX MoE thresholds to `_MOE_GROUPED_B2_MIN_PAIRS = 8`, `_MOE_GROUPED_B3_MIN_PAIRS = 12`, and `_MOE_NAX_MIN_PAIRS_B2/B3 = 64` (preserving `4 * num_experts` fallback on non-NAX M1–M4) and upgraded Radix/checkpoint eviction from pure LRU to benefit-aware retention (`hit_count` + prefix depth + anchor bonus). Accelerated short/medium prompt prefill **`+65.9%` to `+228.8%`** (`zh_tw` `354.2`, `code` `304.3`, `math` `378.7`, `json` `513.6 p/s`) and `B=4` decode **`+5.9%`** (`107.7 → 114.1 agg tok/s`) with `10/10` accuracy and unchanged Peak Metal.
- **256K Production Defaults & Console Sync (`env.py`, `engine_server.py`, `gateway.py`, `scheduler.py`, `.env.example`, `app/InklingTurboConsole/`):** Enabled `disk_kv_cache = True`, `disk_kv_max_gib = 24.0`, and `draft_max_ctx = 0` (Unlimited DFlash 2 across 256K) by default across Python backend, `.env.example`, and SwiftUI Console Autopilot. Full test suite: **`280 passed, 2 skipped, 0 failed`**.
- **Dual-Channel (`A+B`) Sparse Global KV Scoring (`kernels/kv_hadamard.py`, `kernels/paged_kv.py`, `tests/test_kv_hadamard.py`):** Split Quest 64-token cold-page budgets 50/50 between Channel A (upper bound for isolated needles) and Channel B (`0.5*(p_min+p_max)` box midpoint centroid for multi-token semantic passages) across both solo and batched paged Metal 4 kernels (`0 B` extra KV RAM, heterogeneous-batch deduplication guard `-1e20 > -1e30`). Verified on Apple M5 24 GB (`mix18` + `k6_core4` + `k8v4` `sparse=4096`): cuts 32K diverse-context KL **4.76×** (`0.2006 → 0.0421`), raises Top-1 parity `89.6% → 95.8%`, preserves 256K decode speed (`32.43 tok/s`), passes `4/4` long-context / `10/10` hard / `4/4` zh-TW on the 30-item suite ([`dual_channel_ab_acc30.json`](benchmarks/results/dual_channel_ab_acc30.json)), and passes `247 passed, 2 skipped` across the full test suite.

## [0.2.0] - 2026-12-30 (Unified Auto-Turbo Engine, 3-Layer Auto Routing & Redesigned Console)

### Added
- **Multi-Row Grouped 2-bit `VPT=8` MoE Metal Kernel (`kernels/moe_verify.py`, `model.py`):** Compile-time unrolled `M=1..4` `gather_qmm_grouped_b2` and `gather_qmm_grouped_softcapped_swiglu_b2` with L2 expert chunk grouping (`48 <= pairs < 512`), delivering **`1.05×–1.17×`** speedup on M5 Zipfian MoE routing with bit-exact parity (`tests/test_grouped_b2_moe.py`, 52/52 passed).
- **`multi_user` Low-Concurrency Paged Speculative Decoding (`paged_cache.py`, `kernels/paged_kv.py`, `scheduler.py`, `engine_server.py`):** Added atomic `build_verify_context` / `commit_paged_verify`, `force_start` post-wrap SWA ring extraction, 4-tap conv verify rollback hooks, and `B=1` Prompt Lookup + Draft v4 in `multi_user` mode — boosting solo `multi_user` speed from `~26.5–38.5 tok/s` to **`63.84 tok/s`** mean (**Python `85.01 tok/s`**, zh-TW `45.46 tok/s`, JSON `61.07 tok/s`, Peak `11.68 GiB`) while seamlessly transitioning to continuous batching when additional users arrive.
- **3-Layer Zero-Friction Auto-Intelligence:**
  1. **1-Token Model Self-Router (`self_router.py`, `/internal/classify_effort`):** Zero-extra-RAM 5-class (`none/low/medium/high/xhigh`) semantic difficulty classifier running a single forward pass on the already-loaded target model with a compact exact-FP16 system-prompt prefix cache (`50.16 MiB`, cutting classification latency `366.8 ms → 185.1 ms`, short prompts `123 ms`, `0.01 ms` on LRU hit). Achieved **`18/20 (90%)`** vs regex `5/20 (25%)` on unseen zero-magic-word blind tests and **`24/24 (100%)`** across 8 domains at **`75.1 tok/s`** mean decode.
  2. **Dynamic 3-Tier MoE Core Escalation (`config.py`, `scheduler.py`):** Live zero-restart `moe_core_top_k` adaptation per request (`none/low/medium → K=4`, `high → K=5`, `xhigh/max → K=6` native lossless), taking the batch maximum in mixed-effort multi-user batches.
  3. **Keyword-Free Live `UncertaintyEscalator` (`uncertainty.py`, `scheduler.py`):** Computes exact target-logit confidence `p1 = exp(max(z) - logsumexp(z))` (~0.03 ms, zero extra passes) and monotonically escalates `K=4 → 5 → 6` mid-request on sustained hesitation (`0/10` false escalations on trivial traps).
- **Adaptive SWA `INT8` KV Pool (`hardware_profile.py`, `scheduler.py`):** Defaults `multi_user` SWA KV cache to `int8` on `<= 32 GB` Macs (`320 → 160 MiB` SWA pool, zero throughput regression).
- **Pluggable `ModelBackend` Multi-Model Abstraction (`src/inkling_turbo/backends/`, `loader.py`):** Added `Inkling2LoopBackend`, `Qwen3MoEForCausalLM` + `ThinkTagChannelParser`, `GptOssForCausalLM` + `HarmonyChannelParser`, and `BackendRegistry` with auto-dispatch (`tests/test_model_backends.py`).
- **Opt-In `L<=8` Tree Speculative Decoding Primitives (`tree_spec.py`, `dflash2.py`, `cache.py`, `model.py`, `speculative.py`):** Exact Top-2 branching tree verification, `tree_short_conv`, `banded_additive_mask_tree`, and lossless SpecInfer rejection sampling (verified `argmax_equal=True` in fp16; kept `adaptive_tree=False` by default because fused Metal linear verify remains ~12% faster on M5 until custom fused Metal tree kernels are added).
- **Workflow Hardening (`effort_router.py`, `vision.py`, `kernels/moe_nax.py`, `kernels/attention.py`):** Short-followup KV-preserving hysteresis, SHA-256 LRU `VisionEmbeddingCache`, and clean `probe_nax_headers()` / `nax_probe_status()` diagnostics.
- **Native SwiftUI macOS Console v0.2.0 Redesign (`app/InklingTurboConsole/`):**
  - New unified `DesignSystem.swift` (Obsidian/Pearl surfaces, Cyan–Cobalt gradient, `SurfaceCard`, `MetricRingGauge`, `LivePulseDot`, `PageHeaderBar`) and `.hiddenTitleBar` window chrome with upgraded v0.2.0 AppIcon (`scripts/build_macos_app.sh`).
  - Raycast-style **`⌘K` Command Palette** (`CommandPaletteView.swift`) and `⌘1–⌘7` / `⇧⌘O` / `⌘N` shortcuts.
  - **Zero-Friction Hardware Autopilot** replacing redundant legacy presets (automatically selects `multi_user` + Draft v4 + SWA `int8` on `>= 24 GB` Macs or compact `solo_turbo` on `<= 18 GB` Macs).
  - Real-time **`GPU K=4 / K=5 / K=6`** and mid-request **`GPU K4→K5`** escalation badges in `AgentTestView`, upgraded 3-ring telemetry hero + smooth gradient sparklines in `ObservabilityView`, 2×2 one-click client connect cards in `GatewayView`, and severity-filtered obsidian terminal in `LogsView`.

### Changed
- **Default reasoning effort switched to `"auto"`** (`gateway.py`, `agent/runtime.py`) so all clients benefit out of the box from 1-Token Self-Routing + dynamic `K=4/5/6` while preserving fast `none` routing for simple prompts.
- Bumped package and macOS Console bundle versions to `0.2.0` (`pyproject.toml`, `src/inkling_turbo/__init__.py`, `scripts/build_macos_app.sh`).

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
