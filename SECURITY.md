# Security Policy

## Supported Versions

Only the latest release / `main` branch of Inkling-Turbo receives security fixes while the project is in `0.x` development.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities.

Instead, report vulnerabilities privately via [GitHub Security Advisories](https://github.com/ckijficqstrvy/inkling-turbo/security/advisories/new).

Include:
- Affected component (e.g., `gateway.py`, `async_gateway.py`, `agent/safety.py`, `agent/mcp.py`, `InklingTurboConsole`)
- Reproduction steps or proof of concept
- Potential impact (secret exposure, SSRF, sandbox escape, command injection, etc.)
- Environment details (macOS version, Python version, network binding configuration)

## Security Architecture & Deployment Recommendations

- **Loopback by default:** The gateway binds to `127.0.0.1` by default. If you bind to a LAN interface, VPN IP, or `0.0.0.0`, **always set a strong API key** (`api_key`).
- **CORS protection:** When `api_key` / `api_keys` are unset (unauthenticated local mode), the gateway omits `Access-Control-Allow-Origin` by default so arbitrary websites cannot drive your local GPU from a browser. Configure `cors_allowed_origins` explicitly if you need browser access without an API key.
- **File permissions:** Keep `.env`, `server-config.json`, `config/mcp-plugins.json`, and `logs/daemon.state.json` restricted to `0600`. Disk KV offload directories default to a private `0700` user cache path (never shared `/tmp`).
- **Control daemon authentication:** The control daemon listens strictly on `127.0.0.1:18088`, generates a per-launch random `control_token` stored in `0600` `logs/daemon.state.json`, and requires `Authorization: Bearer <token>` on all endpoints except `/api/ping` (plus `X-Inkling-GUI: 1` on mutating `POST` requests).
- **Agent Safety Boundary (Defense-in-Depth, Not an OS Sandbox):** Layer 1 deterministic checks block writes to locked paths, sensitive credential reads/searches (`~/.ssh`, `~/.aws`, `~/.gnupg`, `.env`, `server-config.json`), destructive shell commands, SSRF (including HTTP redirect hops and CGNAT/IPv4-mapped IPv6 targets), and secret exfiltration. Shell regex rules are a guard against accidental damage and basic prompt injection — **not** an OS-level kernel sandbox; run untrusted workloads in a dedicated user account or VM. Additional locked paths can be configured in `config/safety.json` or via `INKLING_LOCKED_PATHS`.
