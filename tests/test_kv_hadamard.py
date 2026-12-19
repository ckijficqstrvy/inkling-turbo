"""Unit tests for FWHT-128 rotated k8v4 Global KV Cache Metal 4 kernels."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.kernels.attention import full_decode_attention_gated
from inkling_turbo.kernels.kv_hadamard import (
    full_decode_attention_k8v4_gated,
    hadamard_k8v4_dequantize,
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
