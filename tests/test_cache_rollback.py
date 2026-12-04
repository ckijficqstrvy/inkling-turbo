"""Verify exact snapshot/rollback equivalence across Global KV, SWA Ring, and ShortConv."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.cache import ConvStateCache, SinkKVCache, SinkRingKVCache
from inkling_turbo.config import LoopConfig, TextConfig
from inkling_turbo.model import Inkling2LoopForCausalLM


def test_sink_ring_kv_wraparound_and_rollback() -> None:
    """Prefill past window W=8, snapshot, write speculative tokens, restore, and verify identical fetch."""
    mx.random.seed(7)
    ring = SinkRingKVCache(max_size=8)
    k0 = mx.random.normal((1, 2, 11, 16), dtype=mx.float16)
    v0 = mx.random.normal((1, 2, 11, 16), dtype=mx.float16)
    ring.update_and_fetch_chrono_with_sink(k0, v0)

    snap = ring.snapshot()
    k_spec = mx.random.normal((1, 2, 3, 16), dtype=mx.float16)
    v_spec = mx.random.normal((1, 2, 3, 16), dtype=mx.float16)
    for t in range(3):
        ring.update_and_fetch_ring_with_sink(k_spec[:, :, t : t + 1], v_spec[:, :, t : t + 1])

    assert ring.offset == 14
    ring.restore(snap)
    assert ring.offset == 11

    k_next = mx.random.normal((1, 2, 1, 16), dtype=mx.float16)
    v_next = mx.random.normal((1, 2, 1, 16), dtype=mx.float16)
    out_k, out_v, oldest, n = ring.update_and_fetch_ring_with_sink(k_next, v_next)

    # Fresh reference ring without speculative tokens
    ref = SinkRingKVCache(max_size=8)
    ref.update_and_fetch_chrono_with_sink(k0, v0)
    ref_k, ref_v, ref_oldest, ref_n = ref.update_and_fetch_ring_with_sink(k_next, v_next)

    mx.eval(out_k, out_v, ref_k, ref_v)
    assert oldest == ref_oldest
    assert n == ref_n
    assert mx.array_equal(out_k, ref_k).item()
    assert mx.array_equal(out_v, ref_v).item()


def test_model_full_state_rollback_logits_identical() -> None:
    """Full synthetic 4-layer (2-loop) model snapshot/restore produces bit-identical logits."""
    mx.random.seed(123)
    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=128,
        unpadded_vocab_size=120,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=4,
        local_layer_ids=[0, 1, 2],
        d_rel=4,
        rel_extent=4,
        sconv_kernel_size=4,
        intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        log_scaling_n_floor=4,
        loop_config=LoopConfig(core_start=1, core_end=3, num_passes=2, gate_rank=8),
    )
    model = Inkling2LoopForCausalLM(cfg)
    model.eval()

    prompt = mx.array([[1, 5, 9, 12, 17, 23]], dtype=mx.int32)  # exceeds sliding_window=4
    cache = model.make_cache()
    logits_p = model(prompt, cache=cache, last_only=True)
    mx.eval(logits_p)

    snap = cache.snapshot()
    # Speculatively advance 3 tokens
    spec_tokens = mx.array([[30, 31, 32]], dtype=mx.int32)
    _ = model(spec_tokens, cache=cache, last_only=False)
    assert cache.offset == 9

    # Rollback to offset 6 and run a single new token
    cache.restore(snap)
    assert cache.offset == 6
    next_tok = mx.array([[42]], dtype=mx.int32)
    logits_after_rollback = model(next_tok, cache=cache, last_only=True)
    mx.eval(logits_after_rollback)

    # Fresh clean run without speculative pollution
    clean_cache = model.make_cache()
    _ = model(prompt, cache=clean_cache, last_only=True)
    logits_clean = model(next_tok, cache=clean_cache, last_only=True)
    mx.eval(logits_clean)

    diff = mx.max(mx.abs(logits_after_rollback - logits_clean)).item()
    assert diff == 0.0, f"Rollback logits differed from clean run: max_diff={diff}"
