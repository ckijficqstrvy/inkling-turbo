# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 6 workflow hardening: effort hysteresis, Vision embedding cache, and NAX probe."""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from inkling_turbo.config import VisionConfig
from inkling_turbo.effort_router import route_reasoning_effort
from inkling_turbo.kernels.attention import nax_probe_status
from inkling_turbo.kernels.moe_nax import probe_nax_headers
from inkling_turbo.vision import Inkling2VisionModel, VisionEmbeddingCache, preprocess_images


def test_effort_router_followup_hysteresis_preserves_kv() -> None:
    # Short conversational follow-up ("為什麼？") stays at sticky="low" without Prefill-breaking upgrade
    eff, _ = route_reasoning_effort(
        [{"role": "user", "content": "為什麼？"}],
        sticky_effort="low",
    )
    assert eff == "low"

    # Explicit deep thinking override MUST still escalate to high
    eff_hi, _ = route_reasoning_effort(
        [{"role": "user", "content": "請仔細思考並一步步詳細推導這題證明"}],
        sticky_effort="low",
    )
    assert eff_hi == "high"


def test_vision_embedding_cache_hit_and_parity() -> None:
    cfg = VisionConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        mlp_ratio=2.0,
        native_patch_size=4,
        adapter_merge_size=2,
        posemb_grid_size=4,
        projection_hidden_dim=64,
        text_hidden_size=48,
    )
    mx.random.seed(11)
    vision = Inkling2VisionModel(cfg)
    mx.eval(vision.parameters())

    img = np.full((8, 8, 3), 120, dtype=np.uint8)
    pv, grid = preprocess_images([img], patch_size=4, merge_size=2, dtype=mx.float32)

    out1 = vision(pv, grid, use_cache=True)
    assert vision._embed_cache.misses == 1
    assert vision._embed_cache.hits == 0

    out2 = vision(pv, grid, use_cache=True)
    assert vision._embed_cache.hits == 1
    mx.eval(out1, out2)
    assert bool(mx.array_equal(out1, out2).item())

    # Bounded LRU eviction check
    small_cache = VisionEmbeddingCache(max_entries=2)
    a = mx.zeros((4, 8), dtype=mx.float16)
    small_cache.put("k1", a)
    small_cache.put("k2", a)
    small_cache.put("k3", a)
    assert small_cache.get("k1") is None
    assert small_cache.get("k3") is not None


def test_nax_header_probe_and_status() -> None:
    st = nax_probe_status()
    assert "nax_available" in st and "mlx_version" in st
    hdr = probe_nax_headers()
    assert "ok" in hdr and "mlx_version" in hdr and "reason" in hdr
    if st["nax_available"]:
        assert hdr["ok"] is True
        assert hdr["missing_headers"] == []
