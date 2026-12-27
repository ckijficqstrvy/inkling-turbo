---
name: security-audit-checklist
description: Audit local code, shell commands, and config files for secret leaks, SSRF, path traversal, and macOS safety boundary compliance.
compatibility: macOS / POSIX
---

# Security Audit Checklist (macOS / Inkling Turbo)

When asked to audit a file, command, or configuration:

1. **Secret & Credential Hygiene**
   - Verify no hardcoded API keys (`ink-*`, `sk-*`, `ghp_*`, `AKIA*`, `AIza*`, `hf_*`, PEM private keys).
   - Confirm secret files (`server-config.json`, `config/mcp-plugins.json`, `.env`) are restricted to `0600` (`chmod 600`).
2. **Workspace & Locked Zone Boundary**
   - Never modify files outside the active workspace without explicit user approval.
   - Never touch locked directories (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/Archive`, `~/Backups`, `~/Documents/Personal`, or custom directories in `INKLING_LOCKED_PATHS`).
3. **Command & Network Safety**
   - Reject unverified `curl | sh`, `sudo`, `launchctl`, `diskutil`, or `rm -rf` commands.
   - Verify outbound URL fetches enforce public-IP SSRF checks (blocking `127.0.0.1`, `10.0.0.0/8`, `169.254.169.254`, `192.168.0.0/16`).
4. **Report Format**
   - Output concise findings grouped by `CRITICAL / HIGH / MEDIUM / LOW` with exact file path and remediation.
