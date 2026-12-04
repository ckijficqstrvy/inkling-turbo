"""Numerical parity, ring-vs-prefill consistency, and coherence checks for Inkling-2-Mini."""

from __future__ import annotations

import mlx.core as mx
import pytest

from inkling_turbo.generate import generate, prefill_prompt, render_chat_prompt
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle


def _is_model_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    if (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists():
        return True
    res = try_to_load_from_cache(DEFAULT_MODEL_REPO, "config.json")
    return isinstance(res, str)


@pytest.fixture(scope="module")
def real_bundle():
    if not _is_model_cached():
        pytest.skip("VisualInference/Inkling-2-Mini-MLX-3bit not yet available locally")
    bundle = load_bundle(DEFAULT_MODEL_REPO)
    assert bundle.weights_gb < 13.0, f"Expected text weights < 13 GiB, got {bundle.weights_gb:.2f}"
    return bundle


def test_real_model_prefill_vs_decode_ring_parity(real_bundle) -> None:
    """Verify single-token SWA ring decode aligns with multi-token prefill on real weights."""
    prompt = render_chat_prompt(
        real_bundle.chat_template,
        [{"role": "user", "content": "1+1等於多少？"}],
        reasoning_effort="none",
    )
    ids = real_bundle.tokenizer.encode(prompt).ids
    assert len(ids) > 10

    # Path A: Full prefill in one shot (GEMM + chronological multi-token SWA)
    cache_full = real_bundle.model.make_cache()
    logits_full = real_bundle.model(mx.array([ids], dtype=mx.int32), cache=cache_full, last_only=True)
    mx.eval(logits_full)

    # Path B: Prefill prefix[:-8], then step-by-step single-token ring decode for last 8 tokens
    cache_step = real_bundle.model.make_cache()
    _ = prefill_prompt(real_bundle, ids[:-8], cache_step, chunk_size=1024)
    logits_step = None
    for tid in ids[-8:]:
        logits_step = real_bundle.model(mx.array([[tid]], dtype=mx.int32), cache=cache_step, last_only=True)
    mx.eval(logits_step)

    # Path C: Repeat Path B to verify strict determinism
    cache_det = real_bundle.model.make_cache()
    _ = prefill_prompt(real_bundle, ids[:-8], cache_det, chunk_size=1024)
    logits_det = None
    for tid in ids[-8:]:
        logits_det = real_bundle.model(mx.array([[tid]], dtype=mx.int32), cache=cache_det, last_only=True)
    mx.eval(logits_det)

    assert mx.max(mx.abs(logits_step - logits_det)).item() == 0.0

    lf = logits_full[0, -1].astype(mx.float32)
    ls = logits_step[0, -1].astype(mx.float32)
    cos = (mx.sum(lf * ls) / (mx.sqrt(mx.sum(lf * lf)) * mx.sqrt(mx.sum(ls * ls)))).item()
    top5_full = mx.argsort(lf)[-5:].tolist()[::-1]
    top5_step = mx.argsort(ls)[-5:].tolist()[::-1]

    assert top5_full == top5_step, f"Top-5 mismatch: {top5_full} vs {top5_step}"
    assert cos > 0.995, f"Cosine similarity too low: {cos}"


def test_real_model_capture_and_coherent_generation(real_bundle) -> None:
    """Verify capture_layer_ids=(5,23,41,48) and coherent Traditional Chinese + Python generation."""
    cache = real_bundle.model.make_cache()
    logits, captured = real_bundle.model(
        mx.array([[200000, 100, 200]], dtype=mx.int32),
        cache=cache,
        last_only=True,
        capture_layer_ids=(5, 23, 41, 48),
    )
    mx.eval(logits, *captured)
    assert len(captured) == 4
    for c in captured:
        assert c.shape == (1, 3, 2304)
        assert not mx.any(mx.isnan(c)).item()

    res_zh = generate(
        real_bundle,
        [{"role": "user", "content": "請用繁體中文回答：台灣的首都是哪裡？請簡短回答。"}],
        max_tokens=48,
        temperature=0.0,
        reasoning_effort="none",
    )
    assert "台北" in res_zh.text or "臺北" in res_zh.text, f"Unexpected zh output: {res_zh.text!r}"

    res_code = generate(
        real_bundle,
        [{"role": "user", "content": "Write a Python function `add(a: int, b: int) -> int` returning a + b."}],
        max_tokens=96,
        temperature=0.0,
        reasoning_effort="none",
    )
    assert "def add" in res_code.text and "return" in res_code.text, f"Unexpected code output: {res_code.text!r}"
