# Release Artifact Drafts (Local Only — Not Uploaded)

This folder holds local draft Model Cards for optional future publication of Inkling-Turbo derived Apache-2.0 weights on Hugging Face. **No weights have been uploaded.**

| Artifact | Local Directory | Card Draft |
|---|---|---|
| Route 3A `mix18` Target Model (`8.94 GiB`) | `models/inkling2-mini-mlx-3a-mix18/` | [`MODEL_CARD_mix18.md`](MODEL_CARD_mix18.md) |
| Stage 2 Draft v4 + 64K Bilingual Shortlist (`~0.99 GB`) | `models/inkling2-dflash2-zhtw/` | [`MODEL_CARD_dflash2_zhtw_v4.md`](MODEL_CARD_dflash2_zhtw_v4.md) |

## Pre-Upload Checklist
1. Confirm final Hugging Face org/username and copyright holder name.
2. Re-verify SHA-256 checksums match the draft cards before uploading.
3. Include repository `LICENSE` (Apache-2.0) and `NOTICE` inside each uploaded Hugging Face repo.
4. Once published, update `.env.example` (commented presets) and optionally `src/inkling_turbo/env.py` defaults.
