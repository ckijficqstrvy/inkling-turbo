# SPDX-License-Identifier: Apache-2.0
"""Tests for ModelBackend abstraction, registry, Qwen3-MoE, and gpt-oss backends."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from inkling_turbo.backends import (
    GptOssBackend,
    GptOssConfig,
    HarmonyChannelParser,
    Inkling2LoopBackend,
    Qwen3MoEBackend,
    Qwen3MoEConfig,
    ThinkTagChannelParser,
    get_backend,
    list_backends,
)
from inkling_turbo.config import RuntimeConfig


def test_backend_registry_resolution() -> None:
    assert isinstance(get_backend("inkling2_loop"), Inkling2LoopBackend)
    assert isinstance(get_backend("qwen3_moe"), Qwen3MoEBackend)
    assert isinstance(get_backend("qwen4_moe"), Qwen3MoEBackend)
    assert isinstance(get_backend("gpt_oss"), GptOssBackend)
    names = {b["name"] for b in list_backends()}
    assert {"inkling2_loop", "qwen3_moe", "gpt_oss"} <= names
    with pytest.raises(ValueError, match="Unsupported model_type"):
        get_backend("unknown_arch_xyz")


def test_kv_geometry_across_backends() -> None:
    ink = Inkling2LoopBackend()
    g_ink = ink.kv_geometry(ink.parse_config({"model_type": "inkling2_loop"}))
    assert (g_ink.num_visits, g_ink.num_swa, g_ink.num_global) == (48, 40, 8)
    assert g_ink.has_short_conv is True

    qwen = Qwen3MoEBackend()
    g_q = qwen.kv_geometry(qwen.parse_config({"model_type": "qwen3_moe", "num_hidden_layers": 24}))
    assert (g_q.num_visits, g_q.num_swa, g_q.num_global) == (24, 0, 24)

    oss = GptOssBackend()
    g_o = oss.kv_geometry(oss.parse_config({"model_type": "gpt_oss", "num_hidden_layers": 24, "sliding_window": 128}))
    assert (g_o.num_visits, g_o.num_swa, g_o.num_global, g_o.sliding_window) == (24, 12, 12, 128)


def test_channel_parsers_streaming() -> None:
    tp = ThinkTagChannelParser()
    evs = []
    for ch in ("<thi", "nk>step 1", "</th", "ink>final answer"):
        evs.extend(tp.feed(ch))
    evs.extend(tp.flush())
    thinking = "".join(t for k, t in evs if k == "thinking")
    final = "".join(t for k, t in evs if k == "final")
    assert thinking == "step 1"
    assert final == "final answer"

    hp = HarmonyChannelParser()
    hevs = []
    for ch in ("<|channel|>analy", "sis<|message|>plan A<|end|><|start|>assistant<|channel|>final<|message|>Done!"):
        hevs.extend(hp.feed(ch))
    hevs.extend(hp.flush())
    assert "".join(t for k, t in hevs if k == "thinking") == "plan A"
    assert "".join(t for k, t in hevs if k == "final") == "Done!"


@pytest.mark.parametrize("bits", [None, 2, 4])
def test_qwen3_moe_backend_forward_and_cache_parity(bits: int | None) -> None:
    backend = Qwen3MoEBackend()
    cfg = Qwen3MoEConfig(
        hidden_size=256,
        num_hidden_layers=2,
        vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        moe_intermediate_size=128,
        num_experts=16,
        num_experts_per_tok=4,
    )
    mx.random.seed(42)
    model = backend.build_model(cfg, RuntimeConfig(moe_top_k=4))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    if bits is not None:
        nn.quantize(model, group_size=64, bits=bits)
        mx.eval(model.parameters())

    prompt = mx.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=mx.int32)
    next_tok = mx.array([[33]], dtype=mx.int32)
    full = mx.concatenate([prompt, next_tok], axis=1)

    logits_full = model(full, cache=None, last_only=True)
    cache = model.make_cache()
    _ = model(prompt, cache=cache, last_only=True)
    logits_step = model(next_tok, cache=cache, last_only=True)
    mx.eval(logits_full, logits_step)

    assert logits_step.shape == (1, 1, 256)
    max_diff = float(mx.max(mx.abs(logits_full - logits_step)).item())
    assert max_diff < 0.08
    assert int(mx.argmax(logits_full).item()) == int(mx.argmax(logits_step).item())


@pytest.mark.parametrize("bits", [None, 2, 4])
def test_gpt_oss_backend_forward_and_cache_parity(bits: int | None) -> None:
    backend = GptOssBackend()
    cfg = GptOssConfig(
        hidden_size=256,
        num_hidden_layers=2,
        vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=128,
        num_local_experts=16,
        experts_per_tok=4,
        sliding_window=16,
    )
    mx.random.seed(99)
    model = backend.build_model(cfg, RuntimeConfig(moe_top_k=4))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    if bits is not None:
        nn.quantize(model, group_size=64, bits=bits)
        mx.eval(model.parameters())

    prompt = mx.array([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=mx.int32)
    next_tok = mx.array([[18]], dtype=mx.int32)
    full = mx.concatenate([prompt, next_tok], axis=1)

    logits_full = model(full, cache=None, last_only=True)
    cache = model.make_cache()
    _ = model(prompt, cache=cache, last_only=True)
    logits_step = model(next_tok, cache=cache, last_only=True)
    mx.eval(logits_full, logits_step)

    assert logits_step.shape == (1, 1, 256)
    max_diff = float(mx.max(mx.abs(logits_full - logits_step)).item())
    assert max_diff < 0.08
    assert int(mx.argmax(logits_full).item()) == int(mx.argmax(logits_step).item())
