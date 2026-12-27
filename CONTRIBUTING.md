# Contributing to Inkling-Turbo

Thank you for your interest in contributing to **Inkling-Turbo**!

## Scope & Hardware Expectations

- **Target architecture:** Inkling-Turbo is specialized for `Inkling-2-Mini` (`inkling2_loop`) on Apple Silicon (macOS 14+ with MLX / Metal).
- **Verified baseline:** Apple M5 24 GB Unified Memory (macOS 27.3, Metal 4 MPP, MLX 0.32.5).
- **Older Apple Silicon (M1–M4):** Non-NAX fallbacks exist (`scaled_dot_product_attention`, native `gather_qmm`, and non-NAX decode paths), and M1–M4 hardware verification reports are especially welcome!
- **Intel Mac / Linux / Windows:** Local MLX inference is not supported; CPU-only Python components (gateway, router, safety boundary, config) are tested in GitHub Actions.

## Development Setup

```bash
git clone https://github.com/ckijficqstrvy/inkling-turbo.git
cd inkling-turbo
uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
```

## Running Tests

### CPU-only / no model weights required
```bash
.venv/bin/pytest tests/test_env_config.py tests/test_effort_router.py tests/test_agent_workbench.py tests/test_server_gateway.py -q
```

### Full suite (Apple Silicon with MLX / model weights as applicable)
```bash
.venv/bin/pytest tests/ -q
```

### macOS SwiftUI Console
```bash
cd app/InklingTurboConsole
swift build -c release
```

## Guidelines

1. **Preserve multi-lingual support:** Keep English, Traditional Chinese (`zh-TW`, Taiwan terminology), and Simplified Chinese (`zh-CN`, Mainland terminology) consistent across docs, CLI/prompts, and the SwiftUI console. Never drop bilingual signals in `effort_router.py` or `shortlist.py`.
2. **Preserve API & config contracts:** Do not break existing `ServerConfig` fields, `solo_turbo` / `multi_user` modes, or OpenAI / Anthropic / Ollama gateway endpoints.
3. **Zero secrets or personal paths:** Never commit API keys, `.env`, `server-config.json`, `config/`, `logs/`, model weights, or machine-specific absolute paths.
4. **License & clean-room compliance:** Contributions must be compatible with Apache-2.0. Do not incorporate code, weights, or outputs from restricted-license models (such as Fermion Community License 1.1).
5. **Reproducible benchmarks:** When proposing kernel or quantization changes, include Apple Silicon model, RAM, macOS version, MLX version, accuracy checks (`accuracy_eval.py` / `accuracy_eval_extended.py`), and peak Metal memory.

## Submitting a Pull Request

- Keep PRs focused and well-scoped.
- Fill out `.github/PULL_REQUEST_TEMPLATE.md` including what was tested (and what hardware you tested on).
- Ensure CI passes before requesting review.
