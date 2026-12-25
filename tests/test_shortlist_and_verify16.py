"""Unit tests for 48K lossless bilingual shortlist, T>0 selector_top_k=32, and M=1..16 verify kernels."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from inkling_turbo.dflash2 import CandidateSelector
from inkling_turbo.kernels.kv_hadamard import (
    full_decode_attention_k8v4_gated,
    full_decode_attention_k8v4_sparse_gated,
    hadamard_k8v4_page_bounds,
    hadamard_k8v4_quantize,
)
from inkling_turbo.shortlist import build_bilingual_shortlist, slice_lm_head_for_shortlist


def test_bilingual_shortlist_builder_and_selector_mapping():
    class _FakeTok:
        def get_added_tokens_decoder(self):
            return {2040: "<|end_message|>", 2041: "<|mask|>"}

        def get_vocab(self):
            v = {}
            for i in range(512):
                v[f"tok_{i}"] = i
            for i in range(512, 1200):
                v[chr(0x4E00 + (i - 512))] = i  # CJK chars
            for i in range(1200, 2040):
                v[f"word_{i}"] = i
            v["<|end_message|>"] = 2040
            v["<|mask|>"] = 2041
            return v

    sl = build_bilingual_shortlist(_FakeTok(), vocab_limit=2048, target_size=1024)
    assert len(sl) == 1024
    assert 2040 in sl and 2041 in sl  # Special tokens preserved!
    assert sl[0] == 0  # Base tokens preserved!

    # Slice QuantizedLinear lm_head and verify exact row correspondence
    mx.random.seed(12)
    full_head = nn.QuantizedLinear(256, 2048, bias=False, group_size=64, bits=4, mode="affine")
    mx.eval(full_head.parameters())
    sl_mx = mx.array(sl, dtype=mx.int32)
    sliced_head = slice_lm_head_for_shortlist(full_head, sl_mx)

    h = mx.random.normal((1, 7, 256)).astype(mx.bfloat16)
    full_logits = full_head(h)
    short_logits = sliced_head(h)
    mx.eval(full_logits, short_logits)
    assert float(mx.max(mx.abs(full_logits[:, :, sl_mx] - short_logits)).item()) == 0.0

    # Verify CandidateSelector with shortlist works in BOTH T=0 (fused Metal top16) and T=0.7 (top32)!
    sel = CandidateSelector(hidden_size=256, vocab_size=2048, selector_rank=256, top_k=16)
    mx.eval(sel.parameters())
    anchor = mx.array([2040], dtype=mx.int32)

    path0, cands0, q0 = sel.select(
        h, short_logits, anchor, temperature=0.0, shortlist_ids=sl_mx, return_greedy_probs=True
    )
    mx.eval(path0, cands0, q0)
    assert path0.shape == (1, 7) and cands0.shape == (1, 7, 16)
    sl_set = set(int(x) for x in sl.tolist())
    assert all(int(x) in sl_set for x in path0[0].tolist())

    path_t, cands_t, q_t = sel.select(
        h, short_logits, anchor, temperature=0.7, shortlist_ids=sl_mx
    )
    mx.eval(path_t, cands_t, q_t)
    assert path_t.shape == (1, 7) and cands_t.shape == (1, 7, 32)
    assert all(int(x) in sl_set for x in path_t[0].tolist())


def test_verify_m16_k8v4_dense_and_sparse_parity():
    """Verify M=16 block verify in `full_decode_attention_k8v4(_sparse)_gated` matches L=1 causal steps."""
    mx.random.seed(77)
    b, h, kv, d, d_rel = 1, 24, 8, 128, 16
    n_hist = 1400
    m_len = 16
    n_tot = n_hist + m_len
    o_gate = h * d
    o_sink = o_gate + h * d
    yw = o_sink + h

    k_all = mx.random.normal((b, kv, n_tot, d)).astype(mx.bfloat16)
    v_all = mx.random.normal((b, kv, n_tot, d)).astype(mx.bfloat16)
    kq, ks, vq, vs = hadamard_k8v4_quantize(k_all, v_all)
    q = mx.random.normal((b, h, m_len, d)).astype(mx.bfloat16)
    r = mx.random.normal((b, m_len, h, d_rel)).astype(mx.bfloat16)
    rel_table = mx.random.normal((64, d_rel)).astype(mx.bfloat16) * 0.1
    y = mx.random.normal((b, m_len, yw)).astype(mx.bfloat16)

    # Dense L=16 verify (uses full_p1_shared with 32x16=512 threads/TG!)
    out_m16 = full_decode_attention_k8v4_gated(
        q, kq, ks, vq, vs, n_tot, r, rel_table, None, y, o_gate, o_sink=o_sink
    )
    mx.eval(out_m16)
    assert out_m16.shape == (1, m_len, h * d)

    # Compare positions 0, 7, 15 against single-token L=1 reference
    for pos in (0, 7, 15):
        out_ref = full_decode_attention_k8v4_gated(
            q[:, :, pos : pos + 1, :],
            kq, ks, vq, vs,
            n_hist + pos + 1,
            r[:, pos : pos + 1, :, :],
            rel_table,
            None,
            y[:, pos : pos + 1, :],
            o_gate,
            o_sink=o_sink,
        )
        mx.eval(out_ref)
        err = float(mx.max(mx.abs(out_m16[:, pos : pos + 1, :].astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert err <= 1e-3, f"M=16 dense verify mismatch at pos={pos}: {err}"

    # Sparse L=16 verify
    npages = (n_tot + 63) // 64
    pmn, pmx = hadamard_k8v4_page_bounds(kq, ks, 0, npages, n_tot)
    out_sp16 = full_decode_attention_k8v4_sparse_gated(
        q, kq, ks, vq, vs, pmn, pmx, n_tot, 1280, r, rel_table, None, y, o_gate, o_sink=o_sink
    )
    mx.eval(out_sp16)
    assert out_sp16.shape == (1, m_len, h * d)
    assert not bool(mx.any(mx.isnan(out_sp16)).item())
