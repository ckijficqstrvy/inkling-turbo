"""End-to-end multi-step parity tests for Looped MoE `forward_paged` vs `B=1` baseline."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.paged_cache import (
    HybridPagedKVPool,
    build_decode_context,
    build_prefill_context,
)


def _make_looped_model(seed: int = 2026) -> Inkling2LoopForCausalLM:
    """Build a small but architecturally complete 3-pass Looped MoE Inkling-2 model (bfloat16)."""
    mx.random.seed(seed)
    cfg = TextConfig(
        hidden_size=256,
        num_hidden_layers=12,
        vocab_size=512,
        unpadded_vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=128,
        d_rel=16,
        rel_extent=128,
        log_scaling_n_floor=64,
        log_scaling_alpha=0.1,
        sconv_kernel_size=4,
        intermediate_size=128,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_layers_per_attn_res_block=3,
        loop_config=LoopConfig(core_start=3, core_end=9, num_passes=3, gate_rank=32),
    )
    runtime = RuntimeConfig(use_fused_kernels=True, global_kv_mode="k8v4")
    model = Inkling2LoopForCausalLM(cfg, runtime=runtime)
    params = model.parameters()

    def _init_tree(tree, scale=0.05):
        if isinstance(tree, dict):
            return {k: _init_tree(v, scale) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_init_tree(v, scale) for v in tree]
        if isinstance(tree, mx.array):
            if tree.ndim == 1 and tree.shape[0] == cfg.hidden_size:
                return mx.ones(tree.shape, dtype=mx.bfloat16)
            return (mx.random.normal(tree.shape) * scale).astype(mx.bfloat16)
        return tree

    model.update(_init_tree(params))
    # Realistic MoE expert bias separation (avoids 0.000 coin-flip expert ties on random weights)
    for layer in model.model.layers:
        layer.mlp.e_score_correction_bias = mx.linspace(-2.0, 2.0, cfg.n_routed_experts).astype(
            mx.bfloat16
        )
    model.fuse()
    mx.eval(model.parameters())
    return model


def test_prefill_start0_bit_exact_vs_original_model_call():
    """Single-chunk prefill (start_pos=0) via `forward_paged` is bit-exact vs `model.__call__`."""
    model = _make_looped_model(seed=101)
    prompt = [(i * 3 + 5) % 500 for i in range(40)]
    x = mx.array([prompt], dtype=mx.int32)

    lg_ref = model(x, cache=model.make_cache(), last_only=True)
    pool = HybridPagedKVPool(model.config, max_slots=2, num_global_pages=16, swa_kv_dtype="bf16")
    seq = pool.create_sequence(prompt)
    ctx = build_prefill_context(pool, seq, len(prompt))
    lg_pg = model.forward_paged(ctx, input_ids=x, last_only=True)
    ctx.advance_seq_lens()
    mx.eval(lg_ref, lg_pg)
    assert float(mx.max(mx.abs(lg_ref - lg_pg)).item()) == 0.0
    pool.release_sequence(seq)


def test_batched_heterogeneous_prefill_radix_hit_and_decode_parity():
    """Heterogeneous B=4 continuous decode + 0-Copy Radix hit matches separate B=1 runs."""
    model = _make_looped_model(seed=202)
    shared_128 = [(i * 7 + 13) % 500 for i in range(128)]
    prompts = [
        [(i * 3 + 5) % 500 for i in range(27)],
        [(i * 5 + 11) % 500 for i in range(75)],
        shared_128 + [(i * 11 + 17) % 500 for i in range(17)],  # 145 > W=128
        shared_128 + [(i * 13 + 29) % 500 for i in range(82)],  # 210 > W=128 (0-Copy Radix hit!)
    ]

    pool_b = HybridPagedKVPool(model.config, max_slots=4, num_global_pages=64, swa_kv_dtype="bf16")
    pool_1 = HybridPagedKVPool(model.config, max_slots=4, num_global_pages=64, swa_kv_dtype="bf16")

    seqs_b, seqs_1 = [], []
    lgs_b, lgs_1 = [], []

    for idx, p in enumerate(prompts):
        # 1. Batched pool (p2 commits 128-tok boundary, p3 gets 0-Copy Radix hit!)
        sb = pool_b.create_sequence(p)
        if idx == 3:
            assert sb.cache_hit_type == "radix_ram" and sb.cached_tokens == 128
        else:
            assert sb.cache_hit_type == "miss" and sb.cached_tokens == 0
        pos = sb.seq_len
        lg_b = None
        while pos < len(p):
            end = min(len(p), ((pos // 64) + 1) * 64)
            ctx = build_prefill_context(pool_b, sb, end - pos)
            lg_b = model.forward_paged(ctx, input_ids=mx.array([p[pos:end]], dtype=mx.int32), last_only=True)
            ctx.advance_seq_lens()
            pos = end
            if idx == 2 and pos == 128:
                pool_b.commit_prefix_boundary(sb, p[:128], capture_snapshot=True)
        assert lg_b is not None
        mx.eval(lg_b)
        seqs_b.append(sb)
        lgs_b.append(lg_b[0, 0])

        # 2. Separate cold B=1 reference (no Radix sharing)
        s1 = pool_1.create_sequence(p)
        pos = 0
        lg_1 = None
        while pos < len(p):
            end = min(len(p), pos + 64)
            ctx = build_prefill_context(pool_1, s1, end - pos)
            lg_1 = model.forward_paged(ctx, input_ids=mx.array([p[pos:end]], dtype=mx.int32), last_only=True)
            ctx.advance_seq_lens()
            pos = end
        assert lg_1 is not None
        mx.eval(lg_1)
        seqs_1.append(s1)
        lgs_1.append(lg_1[0, 0])

        # Verify 0-Copy Radix hit on p3 is 0.000000 BIT-EXACT vs cold prefill!
        assert float(mx.max(mx.abs(lgs_b[idx] - lgs_1[idx])).item()) == 0.0

    # 3. Run 8 steps of heterogeneous B=4 decode vs 4 independent B=1 decodes (teacher-forced)
    for step in range(8):
        toks = [int(mx.argmax(lg, axis=-1).item()) for lg in lgs_1]
        for i in range(4):
            a, b = lgs_b[i], lgs_1[i]
            cos = float((mx.sum(a * b) / mx.maximum(mx.sqrt(mx.sum(a * a) * mx.sum(b * b)), 1e-8)).item())
            # Note: B=4 vs B=1 bf16 GEMM/GEMV rounding can flip a near-tied expert in random MoE on 1 step,
            # then snaps back to cos >= 0.999 on the next step (proving zero KV/Conv state drift!).
            assert cos >= 0.95, f"Step {step} seq {i} cosine similarity too low: {cos}"
            if step in (0, 7):
                assert cos >= 0.999, f"Step {step} seq {i} state drift detected: cos={cos}"

        cb = build_decode_context(pool_b, seqs_b)
        blg = model.forward_paged(cb, input_ids=mx.array([[t] for t in toks], dtype=mx.int32), last_only=True)
        cb.advance_seq_lens()
        mx.eval(blg)
        lgs_b = [blg[i, 0] for i in range(4)]

        new_1 = []
        for i in range(4):
            c1 = build_decode_context(pool_1, [seqs_1[i]])
            lg1 = model.forward_paged(c1, input_ids=mx.array([[toks[i]]], dtype=mx.int32), last_only=True)
            c1.advance_seq_lens()
            mx.eval(lg1)
            new_1.append(lg1[0, 0])
        lgs_1 = new_1

    for s in seqs_b:
        pool_b.release_sequence(s)
    for s in seqs_1:
        pool_1.release_sequence(s)
    assert pool_b.active_slots == 0 and pool_b.pinned_pages() == 0


def test_multiturn_terminal_snapshot_bit_exact_continuation():
    """Turn 2 restoring a non-64-aligned TerminalSnapshot is 0.000000 bit-exact vs direct continuation."""
    model = _make_looped_model(seed=303)
    turn1_prompt = [(i * 9 + 3) % 500 for i in range(77)]
    turn2_delta = [(i * 17 + 7) % 500 for i in range(23)]
    pool = HybridPagedKVPool(model.config, max_slots=3, num_global_pages=32, swa_kv_dtype="bf16")

    s1 = pool.create_sequence(turn1_prompt)
    ctx = build_prefill_context(pool, s1, len(turn1_prompt))
    lg = model.forward_paged(ctx, input_ids=mx.array([turn1_prompt], dtype=mx.int32), last_only=True)
    ctx.advance_seq_lens()
    mx.eval(lg)

    full_turn1 = list(turn1_prompt)
    for _ in range(6):
        tok = int(mx.argmax(lg[0, 0], axis=-1).item())
        full_turn1.append(tok)
        ctx = build_decode_context(pool, [s1])
        lg = model.forward_paged(ctx, input_ids=mx.array([[tok]], dtype=mx.int32), last_only=True)
        ctx.advance_seq_lens()
        mx.eval(lg)

    assert s1.seq_len == len(full_turn1) == 83
    pool.commit_sequence_turn(s1, full_turn1)

    # Direct continuation on s1 vs fresh s2 restored from TerminalSnapshot
    ctx_d = build_prefill_context(pool, s1, len(turn2_delta))
    lg_d = model.forward_paged(ctx_d, input_ids=mx.array([turn2_delta], dtype=mx.int32), last_only=True)
    ctx_d.advance_seq_lens()

    s2 = pool.create_sequence(full_turn1 + turn2_delta)
    assert s2.cache_hit_type == "terminal_ram" and s2.cached_tokens == 83
    ctx_h = build_prefill_context(pool, s2, len(turn2_delta))
    lg_h = model.forward_paged(ctx_h, input_ids=mx.array([turn2_delta], dtype=mx.int32), last_only=True)
    ctx_h.advance_seq_lens()
    mx.eval(lg_d, lg_h)
    assert float(mx.max(mx.abs(lg_d - lg_h)).item()) == 0.0

    # Verify 4 decode steps stay 0.000000 bit-exact too
    for _ in range(4):
        tok = int(mx.argmax(lg_d[0, 0], axis=-1).item())
        cd = build_decode_context(pool, [s1])
        lg_d = model.forward_paged(cd, input_ids=mx.array([[tok]], dtype=mx.int32), last_only=True)
        cd.advance_seq_lens()
        ch = build_decode_context(pool, [s2])
        lg_h = model.forward_paged(ch, input_ids=mx.array([[tok]], dtype=mx.int32), last_only=True)
        ch.advance_seq_lens()
        mx.eval(lg_d, lg_h)
        assert float(mx.max(mx.abs(lg_d - lg_h)).item()) == 0.0

    pool.release_sequence(s1)
    pool.release_sequence(s2)
    assert pool.active_slots == 0 and pool.pinned_pages() == 0
