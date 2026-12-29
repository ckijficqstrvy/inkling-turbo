# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for paged speculative verify rollback and low-concurrency scheduler."""

from __future__ import annotations

import mlx.core as mx
import pytest

from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.paged_cache import (
    HybridPagedKVPool,
    build_decode_context,
    build_prefill_context,
    build_verify_context,
    commit_paged_verify,
)


def _tiny_config(window: int = 16) -> TextConfig:
    return TextConfig(
        hidden_size=256,
        num_hidden_layers=6,
        vocab_size=256,
        unpadded_vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=window,
        d_rel=16,
        rel_extent=window,
        intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_config=LoopConfig(core_start=2, core_end=4, num_passes=2, gate_rank=16),
    )


@pytest.mark.parametrize("swa_dtype", ["bf16", "int8"])
@pytest.mark.parametrize("prompt_len", [10, 22])  # 10 = pre-wrap, 22 = post-wrap (W=16)
@pytest.mark.parametrize("n_keep", [1, 3, 6])
def test_paged_verify_rollback_exact_parity(
    swa_dtype: str, prompt_len: int, n_keep: int
) -> None:
    """Verify block + partial rollback matches 1-token paged decode on next step."""
    cfg = _tiny_config(window=16)
    mx.random.seed(1234)
    model = Inkling2LoopForCausalLM(cfg, runtime=RuntimeConfig(use_fused_kernels=True))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    model.fuse()

    pool_ref = HybridPagedKVPool(
        cfg, max_slots=2, kv_pool_gib=0.05, prefix_cache_max_gib=0.02, swa_kv_dtype=swa_dtype
    )
    pool_ver = HybridPagedKVPool(
        cfg, max_slots=2, kv_pool_gib=0.05, prefix_cache_max_gib=0.02, swa_kv_dtype=swa_dtype
    )

    prompt = [int((i * 17 + 5) % 200) for i in range(prompt_len)]
    verify_block = [42, 43, 44, 45, 46, 47]  # L = 6
    follow_tok = 99

    # Reference: prefill prompt, then prefill ONLY verify_block[:n_keep], then decode follow_tok
    seq_ref = pool_ref.create_sequence(prompt)
    ctx_r0 = build_prefill_context(pool_ref, seq_ref, len(prompt))
    _ = model.forward_paged(ctx_r0, input_ids=mx.array([prompt], dtype=mx.int32), last_only=True)
    ctx_r0.advance_seq_lens()

    ctx_r1 = build_prefill_context(pool_ref, seq_ref, n_keep)
    _ = model.forward_paged(
        ctx_r1, input_ids=mx.array([verify_block[:n_keep]], dtype=mx.int32), last_only=True
    )
    ctx_r1.advance_seq_lens()

    ctx_r_next = build_decode_context(pool_ref, [seq_ref])
    logits_ref = model.forward_paged(
        ctx_r_next, input_ids=mx.array([[follow_tok]], dtype=mx.int32), last_only=True
    )
    ctx_r_next.advance_seq_lens()

    # Speculative verify + rollback: prefill prompt, verify all 6, rollback to n_keep, then decode follow_tok
    seq_ver = pool_ver.create_sequence(prompt)
    ctx_v0 = build_prefill_context(pool_ver, seq_ver, len(prompt))
    _ = model.forward_paged(ctx_v0, input_ids=mx.array([prompt], dtype=mx.int32), last_only=True)
    ctx_v0.advance_seq_lens()

    ctx_vv = build_verify_context(pool_ver, seq_ver, len(verify_block))
    _ = model.forward_paged(
        ctx_vv, input_ids=mx.array([verify_block], dtype=mx.int32), last_only=False
    )
    commit_paged_verify(ctx_vv, n_keep)
    assert seq_ver.seq_len == prompt_len + n_keep

    ctx_v_next = build_decode_context(pool_ver, [seq_ver])
    logits_ver = model.forward_paged(
        ctx_v_next, input_ids=mx.array([[follow_tok]], dtype=mx.int32), last_only=True
    )
    ctx_v_next.advance_seq_lens()

    mx.eval(logits_ref, logits_ver)
    max_diff = float(mx.max(mx.abs(logits_ref - logits_ver)).item())
    # Exact 0.0000 for bf16; tiny requantization rounding (<0.02) for int8 restored ring slots
    tol = 1e-5 if swa_dtype == "bf16" else 0.02
    assert max_diff <= tol, f"max_diff={max_diff} for swa={swa_dtype} prompt={prompt_len} n_keep={n_keep}"
    assert int(mx.argmax(logits_ref[0, 0]).item()) == int(mx.argmax(logits_ver[0, 0]).item())
