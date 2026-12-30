"""Unit tests for FWHT-128 rotated k8v4 Global KV Cache Metal 4 kernels."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.kernels.attention import full_decode_attention_gated
from inkling_turbo.kernels.kv_hadamard import (
    full_decode_attention_k8v4_gated,
    full_decode_attention_k8v4_sparse_gated,
    hadamard_k8v4_dequantize,
    hadamard_k8v4_page_bounds,
    hadamard_k8v4_quantize,
    prefill_attention_k8v4_gated,
)


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12
    return float((num / den).item())


def test_hadamard_k8v4_roundtrip_with_outliers() -> None:
    mx.random.seed(42)
    b, kv, n, d = 1, 8, 256, 128
    k = mx.random.normal((b, kv, n, d), dtype=mx.float16)
    v = mx.random.normal((b, kv, n, d), dtype=mx.float16)
    # Inject strong channel outliers (mimicking real LLM KV outlier channels)
    outlier = mx.zeros((b, kv, n, d), dtype=mx.float16)
    outlier[:, :, :, 0] = 18.0
    outlier[:, :, :, 7] = -14.0
    k = k + outlier
    v = v + outlier * 0.6

    k_q, k_s, v_q, v_s = hadamard_k8v4_quantize(k, v)
    k_rec, v_rec = hadamard_k8v4_dequantize(k_q, k_s, v_q, v_s, out_dtype=mx.float16)
    mx.eval(k_rec, v_rec)

    k_cos = _cosine_sim(k, k_rec)
    v_cos = _cosine_sim(v, v_rec)
    assert k_cos > 0.999, f"Expected K INT8 cosine > 0.999, got {k_cos:.6f}"
    assert v_cos > 0.985, f"Expected V 4-bit FWHT cosine > 0.985, got {v_cos:.6f}"


def test_full_decode_attention_k8v4_parity() -> None:
    mx.random.seed(123)
    b, h, kv, d = 1, 24, 8, 128
    rel_ext, d_rel = 1024, 16
    for length in (1, 8):
        n = 1536 + length
        q = mx.random.normal((b, h, length, d), dtype=mx.float16) * 0.5
        k = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.5
        v = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.5
        r = mx.random.normal((b, length, h, d_rel), dtype=mx.float16) * 0.2
        rel_table = mx.random.normal((rel_ext, d_rel), dtype=mx.float16) * 0.2
        yw = h * d + h
        y = mx.random.normal((b, length, yw), dtype=mx.float16) * 0.3

        # FP16 reference (with trailing zero sink slot)
        k_sink = mx.concatenate([k, mx.zeros((b, kv, 1, d), dtype=mx.float16)], axis=2)
        v_sink = mx.concatenate([v, mx.zeros((b, kv, 1, d), dtype=mx.float16)], axis=2)
        ref = full_decode_attention_gated(
            q, k_sink, v_sink, n, r, rel_table, None, y, o_gate=0, o_sink=h * d
        )

        # k8v4 Hadamard decode
        k_q, k_s, v_q, v_s = hadamard_k8v4_quantize(k, v)
        out = full_decode_attention_k8v4_gated(
            q, k_q, k_s, v_q, v_s, n, r, rel_table, None, y, o_gate=0, o_sink=h * d
        )
        mx.eval(ref, out)
        cos = _cosine_sim(ref, out)
        assert cos > 0.992, f"L={length}: expected attention cosine > 0.992, got {cos:.6f}"


def test_prefill_attention_k8v4_parity() -> None:
    mx.random.seed(999)
    b, h, kv, d = 1, 24, 8, 128
    rel_ext, d_rel = 1024, 16
    prev, length = 1536, 37  # non-multiple of 4 to test tail bounds!
    n = prev + length
    q = mx.random.normal((b, h, length, d), dtype=mx.float16) * 0.5
    k = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.5
    v = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.5
    r = mx.random.normal((b, length, h, d_rel), dtype=mx.float16) * 0.2
    rel_table = mx.random.normal((rel_ext, d_rel), dtype=mx.float16) * 0.2
    yw = h * d + h
    y = mx.random.normal((b, length, yw), dtype=mx.float16) * 0.3

    k_q, k_s, v_q, v_s = hadamard_k8v4_quantize(k, v)
    out_prefill = prefill_attention_k8v4_gated(
        q, k_q, k_s, v_q, v_s, n, r, rel_table, y, o_gate=0, o_sink=h * d
    )

    # Compare last 8 tokens against full_decode_attention_k8v4_gated (must match near-exact!)
    q_tail = q[:, :, -8:, :]
    r_tail = r[:, -8:, :, :]
    y_tail = y[:, -8:, :]
    ref_tail = full_decode_attention_k8v4_gated(
        q_tail, k_q, k_s, v_q, v_s, n, r_tail, rel_table, None, y_tail, o_gate=0, o_sink=h * d
    )
    mx.eval(out_prefill, ref_tail)
    cos = _cosine_sim(out_prefill[:, -8:, :], ref_tail)
    assert cos > 0.9995, f"Expected prefill vs decode k8v4 cosine > 0.9995, got {cos:.6f}"


def test_sparse_page_k8v4_needle_recall_and_parity() -> None:
    """Verify Quest page-level Top-K sparse k8v4 recovers an exact distant needle at N=16384."""
    mx.random.seed(2026)
    b, h, kv, d = 1, 24, 8, 128
    rel_ext, d_rel = 1024, 16
    n = 16384
    length = 8
    q = mx.random.normal((b, h, length, d), dtype=mx.float16) * 0.4
    k = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.3
    v = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.3
    # Plant a sharp needle at position 5432 (middle of 16K haystack!) aligned with q[0, :, 0, :]
    needle_pos = 5432
    needle_k = mx.repeat(q[:, ::3, 0:1, :], 1, axis=1) * 8.0  # sharp needle: exp(14.5) >> 16384
    needle_v = mx.ones((b, kv, 1, d), dtype=mx.float16) * 3.0
    k = mx.concatenate([k[:, :, :needle_pos, :], needle_k, k[:, :, needle_pos + 1 :, :]], axis=2)
    v = mx.concatenate([v[:, :, :needle_pos, :], needle_v, v[:, :, needle_pos + 1 :, :]], axis=2)

    r = mx.random.normal((b, length, h, d_rel), dtype=mx.float16) * 0.1
    rel_table = mx.random.normal((rel_ext, d_rel), dtype=mx.float16) * 0.1
    yw = h * d + h
    y = mx.random.normal((b, length, yw), dtype=mx.float16) * 0.3

    k_q, k_s, v_q, v_s = hadamard_k8v4_quantize(k, v)
    num_pages = (n + 63) // 64
    p_min, p_max = hadamard_k8v4_page_bounds(k_q, k_s, 0, num_pages, n)

    dense_out = full_decode_attention_k8v4_gated(
        q, k_q, k_s, v_q, v_s, n, r, rel_table, None, y, o_gate=0, o_sink=h * d
    )
    sparse_out = full_decode_attention_k8v4_sparse_gated(
        q, k_q, k_s, v_q, v_s, p_min, p_max, n, 4096, r, rel_table, None, y, o_gate=0, o_sink=h * d
    )
    mx.eval(dense_out, sparse_out)
    # Heads ::3 attend sharply to the planted needle at pos 5432 -> sparse must recover them near-exact!
    d_heads = dense_out[:, 0, :].reshape(h, d)
    s_heads = sparse_out[:, 0, :].reshape(h, d)
    cos_needle_heads = _cosine_sim(d_heads[::3], s_heads[::3])
    cos_all = _cosine_sim(d_heads, s_heads)
    assert cos_needle_heads > 0.999, f"Expected needle-head cosine > 0.999, got {cos_needle_heads:.6f}"
    assert cos_all > 0.97, f"Expected overall cosine > 0.97, got {cos_all:.6f}"


def test_sparse_dual_channel_recovers_semantic_passage_under_high_variance_decoys() -> None:
    """Verify Channel B (box midpoint centroid) rescues coherent multi-token passages crowded out by noisy Channel A decoys."""
    mx.random.seed(2027)
    b, h, kv, d = 1, 24, 8, 128
    rel_ext, d_rel = 1024, 16
    n = 8192  # 128 pages
    length = 1
    q = mx.ones((b, h, length, d), dtype=mx.float16) * 0.6
    # Background pages: zero-mean HIGH-variance noise -> huge Channel A upper bound, near-zero Channel B midpoint!
    k = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 2.5
    v = mx.random.normal((b, kv, n, d), dtype=mx.float16) * 0.1
    # Plant a coherent 64-token semantic passage at page 40 (pos 2560..2624): moderate amplitude (lower Channel A
    # than 2.5-sigma noise boxes, but strong positive mean aligned with q -> top Channel B midpoint!)
    p_start, p_end = 40 * 64, 41 * 64
    sem_k = mx.ones((b, kv, 64, d), dtype=mx.float16) * 1.4
    sem_v = mx.ones((b, kv, 64, d), dtype=mx.float16) * 4.0
    k = mx.concatenate([k[:, :, :p_start, :], sem_k, k[:, :, p_end:, :]], axis=2)
    v = mx.concatenate([v[:, :, :p_start, :], sem_v, v[:, :, p_end:, :]], axis=2)

    r = mx.zeros((b, length, h, d_rel), dtype=mx.float16)
    rel_table = mx.zeros((rel_ext, d_rel), dtype=mx.float16)
    yw = h * d + h
    y = mx.zeros((b, length, yw), dtype=mx.float16)

    k_q, k_s, v_q, v_s = hadamard_k8v4_quantize(k, v)
    num_pages = (n + 63) // 64
    p_min, p_max = hadamard_k8v4_page_bounds(k_q, k_s, 0, num_pages, n)

    dense_out = full_decode_attention_k8v4_gated(
        q, k_q, k_s, v_q, v_s, n, r, rel_table, None, y, o_gate=0, o_sink=h * d
    )
    sparse_out = full_decode_attention_k8v4_sparse_gated(
        q, k_q, k_s, v_q, v_s, p_min, p_max, n, 1536, r, rel_table, None, y, o_gate=0, o_sink=h * d
    )
    mx.eval(dense_out, sparse_out)
    cos = _cosine_sim(dense_out, sparse_out)
    assert cos > 0.99, f"Expected Dual-Channel B to recover coherent semantic passage (cos > 0.99), got {cos:.6f}"

