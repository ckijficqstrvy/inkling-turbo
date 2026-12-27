# Security Policy

## Supported Versions

Only the latest release / `main` branch of Inkling-Turbo receives security fixes while the project is in `0.x` development.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities.

Instead, report vulnerabilities privately via GitHub Security Advisories (once the repository is public) or by contacting the maintainer at `[SECURITY_CONTACT_EMAIL]`.

Include:
- Affected component (e.g., `gateway.py`, `async_gateway.py`, `agent/safety.py`, `agent/mcp.py`, `InklingTurboConsole`)
- Reproduction steps or proof of concept
- Potential impact (secret exposure, SSRF, sandbox escape, command injection, etc.)
- Environment details (macOS version, Python version, network binding configuration)

## Security Architecture & Deployment Recommendations

- **Loopback by default:** The gateway binds to `127.0.0.1` by default. If you bind to a LAN interface, VPN IP, or `0.0.0.0`, **always set a strong API key** (`api_key`).
- **File permissions:** Keep `.env`, `server-config.json`, and `config/mcp-plugins.json` restricted to `0600`.
- **Agent Safety Boundary:** Layer 1 deterministic checks block writes to locked paths, sensitive credential directories (`~/.ssh`, `~/.aws`, `~/.gnupg`), destructive shell commands, SSRF to private/metadata IPs, and secret exfiltration. Additional locked paths can be configured in `config/safety.json` or via `INKLING_LOCKED_PATHS`.
- **Local daemon isolation:** The control daemon listens strictly on `127.0.0.1:18088` and requires the `X-Inkling-GUI` header for mutating requests.
