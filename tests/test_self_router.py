# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 1-Token Model Self-Router (Route B) invariants, caching, and probability mapping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.self_router import ModelSelfRouter, _score_to_tier, _softmax5


class _StubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in ("0", "1", "2", "3", "4"):
            return [100 + int(text)]
        return [1, 2, 3, 4]


class _StubModel:
    def __init__(self, target_digit: int = 2) -> None:
        self.target_digit = target_digit
        self.calls = 0
        self.runtime = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=True)

    def __call__(self, input_ids: mx.array, cache: Any = None, last_only: bool = True, runtime_override: Any = None) -> mx.array:
        self.calls += 1
        assert cache is None
        assert last_only is True
        logits = mx.zeros((1, 1, 128), dtype=mx.float32)
        hot = mx.zeros((128,), dtype=mx.float32)
        vals = [0.0] * 128
        vals[100 + self.target_digit] = 10.0
        hot = mx.array(vals, dtype=mx.float32)
        return logits + hot


def _make_stub_bundle(target_digit: int = 2) -> Any:
    return SimpleNamespace(
        model=_StubModel(target_digit=target_digit),
        tokenizer=_StubTokenizer(),
        chat_template="",
    )


def test_softmax5_and_score_to_tier_boundaries() -> None:
    p = _softmax5([0.0, 0.0, 10.0, 0.0, 0.0])
    tier, score = _score_to_tier(p)
    assert tier == "medium"
    assert abs(score - 2.0) < 0.05

    assert _score_to_tier((0.9, 0.1, 0.0, 0.0, 0.0))[0] == "none"
    assert _score_to_tier((0.1, 0.8, 0.1, 0.0, 0.0))[0] == "low"
    assert _score_to_tier((0.0, 0.1, 0.7, 0.2, 0.0))[0] == "medium"
    assert _score_to_tier((0.0, 0.0, 0.1, 0.8, 0.1))[0] == "high"
    assert _score_to_tier((0.0, 0.0, 0.0, 0.2, 0.8))[0] == "xhigh"


def test_self_router_classify_cache_overrides_tools_and_sticky() -> None:
    bundle = _make_stub_bundle(target_digit=3)
    router = ModelSelfRouter(bundle)

    # First call hits model (1 GPU pass) -> high
    r1 = router.classify([{"role": "user", "content": "Unseen novel physics paradox question."}])
    assert r1.effort == "high"
    assert r1.source == "self_model"
    assert bundle.model.calls == 1

    # Second identical call hits digest LRU cache (0 GPU passes)
    r2 = router.classify([{"role": "user", "content": "Unseen novel physics paradox question."}])
    assert r2.effort == "high"
    assert r2.source == "cache"
    assert bundle.model.calls == 1

    # Explicit override skips GPU completely
    r_fast = router.classify([{"role": "user", "content": "快速回答：海盜分金幣"}])
    assert r_fast.effort == "none"
    assert r_fast.source == "override"
    assert bundle.model.calls == 1

    # Trivial greeting skips GPU completely, tool-mode enforces floor=low
    r_hi = router.classify([{"role": "user", "content": "你好！"}], has_tools=True)
    assert r_hi.effort == "low"
    assert r_hi.source == "override"
    assert bundle.model.calls == 1

    # Sticky floor preserves Prefix KV Cache (never downgrades)
    bundle_zero = _make_stub_bundle(target_digit=0)
    router_zero = ModelSelfRouter(bundle_zero)
    r_sticky = router_zero.classify(
        [{"role": "user", "content": "Another question"}],
        sticky_effort="medium",
    )
    assert r_sticky.effort == "medium"
