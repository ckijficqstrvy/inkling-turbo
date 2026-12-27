## Summary
Describe what changed and why.

## Checklist
- [ ] No secrets, `.env`, `server-config.json`, `config/`, `logs/`, model weights, or hardcoded personal paths added.
- [ ] Existing `ServerConfig` fields, `solo_turbo` / `multi_user` modes, and API contracts remain compatible.
- [ ] Bilingual / trilingual support preserved (`effort_router.py`, `shortlist.py`, docs/UI as applicable).
- [ ] Third-party attributions updated in `NOTICE` if applicable (Apache-2.0 compatible; zero restricted-license model code/weights/outputs).
- [ ] Relevant tests pass (specify hardware used below).

## Verification
- **Hardware / OS / MLX:** (e.g., CPU-only CI, Apple M5 24 GB / macOS 27.3 / MLX 0.32.5)
- **Commands run:**
  - `pytest ...`
  - `swift build -c release` (if Console changed)
