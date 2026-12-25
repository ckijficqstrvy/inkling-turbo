"""Unit tests for Phase 6 confidence-gated adaptive verification."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.dflash2 import CandidateSelector
from inkling_turbo.kernels.draft import candidate_select_path_fused
from inkling_turbo.speculative import _choose_adaptive_verify_len


def test_choose_adaptive_verify_len_min_p() -> None:
    probs = [0.95, 0.80, 0.20, 0.90, 0.95, 0.95, 0.95]
    assert (
        _choose_adaptive_verify_len(
            probs, mode="min_p", min_p=0.35, conf_power=1.0, max_len=8
        )
        == 3
    )
    assert (
        _choose_adaptive_verify_len(
            [0.10, 0.90, 0.90], mode="min_p", min_p=0.35, conf_power=1.0, max_len=4
        )
        == 1
    )
    assert (
        _choose_adaptive_verify_len(
            [0.99] * 7, mode="min_p", min_p=0.35, conf_power=1.0, max_len=8
        )
        == 8
    )


def test_choose_adaptive_verify_len_roofline() -> None:
    # Very high confidence -> keep full L=8
    assert (
        _choose_adaptive_verify_len(
            [0.98] * 7, mode="roofline", min_p=0.35, conf_power=1.0, max_len=8
        )
        == 8
    )
    # Very low confidence -> truncate to L=1 (verify anchor only)
    assert (
        _choose_adaptive_verify_len(
            [0.05] * 7, mode="roofline", min_p=0.35, conf_power=1.0, max_len=8
        )
        == 1
    )
    # High first 2, collapsed tail -> truncate to L=3
    chosen = _choose_adaptive_verify_len(
        [0.90, 0.85, 0.05, 0.05, 0.05, 0.05, 0.05],
        mode="roofline",
        min_p=0.35,
        conf_power=1.0,
        max_len=8,
    )
    assert chosen == 3

    # Long-context (>=4K) roofline: high confidence still keeps L=8, low confidence truncates to L=1
    assert (
        _choose_adaptive_verify_len(
            [0.98] * 7, mode="roofline", min_p=0.35, conf_power=1.0, max_len=8, context_len=8192
        )
        == 8
    )
    assert (
        _choose_adaptive_verify_len(
            [0.05] * 7, mode="roofline", min_p=0.35, conf_power=1.0, max_len=8, context_len=8192
        )
        == 1
    )
    # Mid-context interpolation stays within valid bounds
    mid = _choose_adaptive_verify_len(
        [0.85, 0.70, 0.40, 0.35, 0.30, 0.25, 0.20],
        mode="roofline",
        min_p=0.35,
        conf_power=1.0,
        max_len=8,
        context_len=2048,
    )
    assert 1 <= mid <= 8


def test_candidate_select_greedy_probs_parity() -> None:
    mx.random.seed(7)
    gamma, rank, top_k, vocab = 7, 256, 16, 4096
    sel = CandidateSelector(hidden_size=512, vocab_size=vocab, selector_rank=rank, top_k=top_k)
    mx.eval(sel.parameters())

    raw_logits = mx.random.normal((1, gamma, vocab), dtype=mx.float32) * 3.0
    hidden = mx.random.normal((1, gamma, 512), dtype=mx.float32)
    anchor_ids = mx.array([19], dtype=mx.int32)

    cands = mx.argpartition(raw_logits, -top_k, axis=-1)[..., -top_k:]
    unary = mx.take_along_axis(raw_logits, cands, axis=-1)
    h_proj = sel.hidden_projection(hidden).astype(mx.float32)

    fused_path, fused_q = candidate_select_path_fused(
        cands,
        unary,
        h_proj,
        sel.predecessor_codebook.weight,
        sel.successor_codebook.weight,
        anchor_ids,
        temperature=0.0,
        softcap=30.0,
        softcap_after=True,
        return_greedy_probs=True,
    )
    assert fused_q is not None
    mx.eval(fused_path, fused_q)

    # Verify probabilities sum to 1.0 at every position and argmax matches fused_path
    sums = mx.sum(fused_q, axis=-1)[0].tolist()
    for s in sums:
        assert abs(s - 1.0) < 1e-4
    top_pos = mx.argmax(fused_q, axis=-1)
    top_ids = mx.take_along_axis(cands, top_pos[..., None], axis=-1)[..., 0]
    mx.eval(top_ids)
    assert top_ids.tolist() == fused_path.tolist()
