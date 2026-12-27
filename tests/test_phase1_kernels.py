"""Unit tests for every Phase 1 custom Metal kernel and end-to-end fused parity."""

from __future__ import annotations

import math

import mlx.core as mx
import pytest

from inkling_turbo.cache import SinkKVCache, SinkRingKVCache
from inkling_turbo.config import RuntimeConfig
from inkling_turbo.generate import render_chat_prompt
from inkling_turbo.kernels.attention import (
    attn_prep,
    band_attention_nax,
    full_decode_attention_1pass_gated,
    full_decode_attention_gated,
    nax_available,
    ring_decode_attention_1pass_gated,
    ring_decode_attention_gated,
    swa_sconv_attn_prep_1tok,
)
from inkling_turbo.kernels.conv import dynamic_conv, short_conv
from inkling_turbo.kernels.depth import NormCache, attention_residual, depth_mix, message_gates
from inkling_turbo.kernels.moe import (
    combine_routes,
    combine_routes_sconv_1tok,
    route_decode,
    softcapped_swiglu_fused,
)
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import (
    _attention_residual,
    _combine_routes,
    _route,
    _softcapped_swiglu,
    banded_additive_mask,
    l2_clip,
)


def test_short_conv_and_dynamic_conv_kernels() -> None:
    mx.random.seed(11)
    for length in (1, 64):
        x = mx.random.normal((1, length, 256), dtype=mx.bfloat16)
        state = mx.random.normal((1, 3, 256), dtype=mx.float32)
        w = mx.random.normal((256, 4, 1), dtype=mx.float32)
        res = mx.random.normal((1, length, 256), dtype=mx.float32)

        # Without residual
        out_k, ns_k = short_conv(x, state, w)
        ctx = mx.concatenate([state, x.astype(mx.float32)], axis=1)
        ref = ((mx.conv1d(ctx, w, groups=256) + x.astype(mx.float32)) / math.sqrt(5)).astype(mx.bfloat16)
        ns_ref = ctx[:, -3:]
        mx.eval(out_k, ns_k, ref, ns_ref)
        assert mx.max(mx.abs(out_k.astype(mx.float32) - ref.astype(mx.float32))).item() < 2e-2
        assert mx.max(mx.abs(ns_k - ns_ref)).item() < 1e-4

        # With residual
        out_r, _ = short_conv(x, state, w, residual=res, out_dtype=mx.float32)
        ref_r = ref.astype(mx.float32) + res
        mx.eval(out_r, ref_r)
        assert mx.max(mx.abs(out_r - ref_r)).item() < 2e-2

        # Dynamic conv
        xc = mx.random.normal((1, length, 1024), dtype=mx.bfloat16)
        sc = mx.random.normal((1, 3, 1024), dtype=mx.float32)
        sw = mx.random.normal((4, 1024), dtype=mx.float32)
        dyn = mx.random.normal((1, length, 8 * 4), dtype=mx.float32)
        do, dns = dynamic_conv(xc, sc, sw, dyn, heads=8)
        dctx = mx.concatenate([sc, xc.astype(mx.float32)], axis=1)
        wts = sw.T.reshape(8, -1, 4) + dyn.reshape(1, length, 8, 1, 4)
        dref = mx.zeros((1, length, 8, 128), dtype=mx.float32)
        for lag in range(4):
            dref = dref + dctx[:, 3 - lag : 3 - lag + length].reshape(1, length, 8, 128) * wts[..., lag]
        dref = ((dref.reshape(1, length, 1024) + xc.astype(mx.float32)) / math.sqrt(9)).astype(mx.bfloat16)
        mx.eval(do, dns, dref)
        assert mx.max(mx.abs(do.astype(mx.float32) - dref.astype(mx.float32))).item() < 2e-2


def test_depth_attention_residual_and_message_gates() -> None:
    mx.random.seed(22)
    h = 2304
    blocks = [mx.random.normal((1, 1, h), dtype=mx.bfloat16) for _ in range(3)]
    x = mx.random.normal((1, 1, h), dtype=mx.bfloat16)
    q = mx.random.normal((48, h), dtype=mx.float32)
    nw = mx.random.normal((h,), dtype=mx.bfloat16)

    mixed_k, normed_k = attention_residual([*blocks, x], q, norm_weight=nw, write_mixed=True, out_dtype=mx.bfloat16)
    mixed_r = _attention_residual(mx.stack([*blocks, x], axis=-2), q, True)
    normed_r = (mx.fast.rms_norm(mixed_r, None, 1e-6) * nw.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(mixed_k, normed_k, mixed_r, normed_r)
    assert mx.max(mx.abs(mixed_k - mixed_r)).item() < 1e-2
    assert mx.mean(mx.abs(mixed_k - mixed_r)).item() < 1e-3
    assert mx.max(mx.abs(normed_k.astype(mx.float32) - normed_r.astype(mx.float32))).item() < 4e-2
    assert mx.mean(mx.abs(normed_k.astype(mx.float32) - normed_r.astype(mx.float32))).item() < 1e-3

    # depth_mix with fused 1-token attn_sconv
    nc = NormCache()
    attn = mx.random.normal((1, 1, h), dtype=mx.bfloat16)
    st = mx.random.normal((1, 3, h), dtype=mx.float32)
    cw = mx.random.normal((h, 4, 1), dtype=mx.float32)
    base = mx.random.normal((1, 1, h), dtype=mx.bfloat16)
    q1 = mx.random.normal((h,), dtype=mx.float32)
    dm = depth_mix(nc, blocks, q1, norm_weight=nw, out_dtype=mx.bfloat16, conv=(attn, st, cw, base))

    res_ref, ns_ref = short_conv(attn, st, cw, residual=base, out_dtype=mx.float32)
    mix1 = _attention_residual(mx.stack([*blocks, res_ref], axis=-2), q1, True)
    n1_ref = (mx.fast.rms_norm(mix1, None, 1e-6) * nw.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(dm["res_out"], dm["nstate"], dm["normed"], res_ref, ns_ref, n1_ref)
    assert mx.max(mx.abs(dm["res_out"] - res_ref)).item() < 2e-2
    assert mx.max(mx.abs(dm["nstate"] - ns_ref)).item() < 1e-4
    assert mx.max(mx.abs(dm["normed"].astype(mx.float32) - n1_ref.astype(mx.float32))).item() < 2e-2

    # message_gates for QH=1 and QH=3
    for qh, gates in ((1, 3), (3, 3), (1, 1)):
        h_in = mx.random.normal((2, qh, h), dtype=mx.float32)
        msgs = mx.random.normal((2, 4, h), dtype=mx.float32)
        down = mx.random.normal((gates, 64, 2 * h), dtype=mx.bfloat16)
        fg = mx.random.normal((gates, 2 * h, 64), dtype=mx.float32)
        w_n = mx.random.normal((qh, h) if qh > 1 else (h,), dtype=mx.bfloat16)
        moff = 3 if gates == 1 else 0
        out_g = message_gates(h_in, msgs, moff, gates, down, fg, w_n)

        h3 = mx.broadcast_to(h_in.transpose(1, 0, 2), (gates, 2, h))
        m3 = msgs[:, moff : moff + gates, :].transpose(1, 0, 2)
        pair = mx.concatenate([mx.fast.rms_norm(h3, None, 1e-6), mx.fast.rms_norm(m3, None, 1e-6)], axis=-1)
        z = (pair.astype(mx.bfloat16) @ down.swapaxes(-1, -2)).astype(mx.float32)
        fgo = mx.tanh(z @ fg.swapaxes(-1, -2))
        blended = (1.0 - fgo[..., :h]) * h3 + fgo[..., h:] * m3
        wn_b = w_n[:, None, :].astype(mx.float32) if qh > 1 else w_n[None, None, :].astype(mx.float32)
        ref_g = (mx.fast.rms_norm(blended, None, 1e-6) * wn_b).astype(mx.bfloat16)
        mx.eval(out_g, ref_g)
        assert mx.max(mx.abs(out_g.astype(mx.float32) - ref_g.astype(mx.float32))).item() < 3e-2


def test_attention_kernels_ring_full_and_nax() -> None:
    mx.random.seed(33)
    h, kv, d, d_rel, rel_ext = 24, 8, 128, 16, 1024
    # 1. attn_prep
    nq, ng, nr = h * d, h * d, h * d_rel
    y = mx.random.normal((1, 4, nq + ng + nr), dtype=mx.bfloat16)
    k = mx.random.normal((1, 4, kv * d), dtype=mx.bfloat16)
    v = mx.random.normal((1, 4, kv * d), dtype=mx.bfloat16)
    qs = mx.random.normal((h, d), dtype=mx.bfloat16)
    rs = mx.random.normal((h, d_rel), dtype=mx.bfloat16)
    q_k, k_k, v_k, r_k = attn_prep(y, k, v, qs, rs, nq + ng, h, kv, d_rel, 22.6274, 8.0, 1e-6, offset=8190, log_scaling=(0.1, 8192))

    q_r = l2_clip(y[..., :nq].reshape(1, 4, h, d), 22.6274, qs)
    k_r = l2_clip(k.reshape(1, 4, kv, d), 22.6274)
    v_r = mx.fast.rms_norm(v.reshape(1, 4, kv, d).astype(mx.float32), None, 1e-6).astype(mx.bfloat16)
    r_r = l2_clip(y[..., nq + ng :].reshape(1, 4, h, d_rel), 8.0, rs)
    pos = mx.arange(4) + 8190 + 1
    tau = 1.0 + 0.1 * mx.log(mx.maximum(pos / 8192.0, 1.0))
    q_r = (q_r.astype(mx.float32) * tau[..., None, None]).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    r_r = (r_r.astype(mx.float32) * tau[..., None, None]).astype(mx.bfloat16)
    k_r, v_r = k_r.transpose(0, 2, 1, 3), v_r.transpose(0, 2, 1, 3)
    mx.eval(q_k, k_k, v_k, r_k, q_r, k_r, v_r, r_r)
    assert mx.max(mx.abs(q_k.astype(mx.float32) - q_r.astype(mx.float32))).item() < 3e-2
    assert mx.max(mx.abs(k_k.astype(mx.float32) - k_r.astype(mx.float32))).item() < 2e-2
    assert mx.max(mx.abs(v_k.astype(mx.float32) - v_r.astype(mx.float32))).item() < 2e-2
    assert mx.max(mx.abs(r_k.astype(mx.float32) - r_r.astype(mx.float32))).item() < 2e-2

    # 2. ring_decode_attention_gated (partial & wrapped)
    rel_proj = mx.random.normal((d_rel, rel_ext), dtype=mx.bfloat16)
    rel_t = mx.contiguous(rel_proj.T)
    for prefill_len in (25, 1100):
        ring = SinkRingKVCache(1024)
        kp = mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16)
        vp = mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16)
        ring.update_and_fetch_chrono_with_sink(kp, vp)

        y1 = mx.random.normal((1, 1, nq + ng), dtype=mx.bfloat16)
        q1 = mx.random.normal((1, h, 1, d), dtype=mx.bfloat16)
        k1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        v1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        r1 = mx.random.normal((1, 1, h, d_rel), dtype=mx.bfloat16)
        sinks1 = mx.random.normal((1, h, 1), dtype=mx.bfloat16)

        # Reference chrono
        ring_ref = SinkRingKVCache(1024)
        ring_ref.restore(ring.snapshot())
        kr_c, vr_c = ring_ref.update_and_fetch_chrono_with_sink(k1, v1)
        sz = kr_c.shape[2] - 1
        m_c = banded_additive_mask(r1, rel_proj, sz - 1, sz, 1024, rel_ext, shape_ref=kr_c[..., :sz, :])
        m_c = mx.concatenate([m_c, sinks1[..., None].astype(m_c.dtype)], axis=-1)
        out_c = mx.fast.scaled_dot_product_attention(q1, kr_c, vr_c, scale=d**-0.5, mask=m_c)
        out_c = out_c.transpose(0, 2, 1, 3).reshape(1, 1, -1)
        out_c = (out_c.astype(mx.float32) * mx.sigmoid(y1[..., nq:].astype(mx.float32))).astype(mx.bfloat16)

        k_buf, v_buf, oldest, n = ring.update_and_fetch_ring_with_sink(k1, v1)
        out_k = ring_decode_attention_gated(q1, k_buf, v_buf, n, oldest, 1024, r1, rel_t, sinks1, y1, nq)
        mx.eval(out_c, out_k)
        assert mx.max(mx.abs(out_k.astype(mx.float32) - out_c.astype(mx.float32))).item() < 3e-2

    # 3. full_decode_attention_gated (n=17, n=1200)
    for n_ctx in (17, 1200):
        skv = SinkKVCache()
        kp = mx.random.normal((1, kv, n_ctx, d), dtype=mx.bfloat16)
        vp = mx.random.normal((1, kv, n_ctx, d), dtype=mx.bfloat16)
        skv.update_and_fetch_with_sink(kp, vp)
        y1 = mx.random.normal((1, 1, nq + ng), dtype=mx.bfloat16)
        q1 = mx.random.normal((1, h, 1, d), dtype=mx.bfloat16)
        k1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        v1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        r1 = mx.random.normal((1, 1, h, d_rel), dtype=mx.bfloat16)
        sinks1 = mx.random.normal((1, h, 1), dtype=mx.bfloat16)

        k_all, v_all = skv.update_and_fetch_with_sink(k1, v1)
        out_k = full_decode_attention_gated(q1, k_all, v_all, skv.offset, r1, rel_t, sinks1, y1, nq)
        m_f = banded_additive_mask(r1, rel_proj, skv.offset - 1, skv.offset, 0, rel_ext, shape_ref=k_all[..., : skv.offset, :])
        m_f = mx.concatenate([m_f, sinks1[..., None].astype(m_f.dtype)], axis=-1)
        out_f = mx.fast.scaled_dot_product_attention(q1, k_all, v_all, scale=d**-0.5, mask=m_f)
        out_f = out_f.transpose(0, 2, 1, 3).reshape(1, 1, -1)
        out_f = (out_f.astype(mx.float32) * mx.sigmoid(y1[..., nq:].astype(mx.float32))).astype(mx.bfloat16)
        mx.eval(out_k, out_f)
        assert mx.max(mx.abs(out_k.astype(mx.float32) - out_f.astype(mx.float32))).item() < 3e-2

    # 4. band_attention_nax (global & sliding, aligned & unaligned)
    if not nax_available():
        import pytest
        pytest.skip("Requires Apple M5 Metal 4 NAX")
    for ql, kl, sliding in ((64, 64, 0), (55, 130, 0), (64, 1100, 1024)):
        qn = mx.random.normal((1, h, ql, d), dtype=mx.bfloat16)
        kn = mx.random.normal((1, kv, kl, d), dtype=mx.bfloat16)
        vn = mx.random.normal((1, kv, kl, d), dtype=mx.bfloat16)
        rn = mx.random.normal((1, ql, h, d_rel), dtype=mx.bfloat16)
        sn = mx.random.normal((1, h, ql), dtype=mx.bfloat16)
        rl = (rn @ rel_proj).transpose(0, 2, 1, 3)
        onax = band_attention_nax(qn, kn, vn, rl, sn, rel_ext, sliding=sliding)

        m_n = banded_additive_mask(rn, rel_proj, kl - ql, kl, sliding, rel_ext, shape_ref=kn)
        m_n = mx.concatenate([m_n, sn[..., None].astype(m_n.dtype)], axis=-1)
        zeros = mx.zeros((1, kv, 1, d), dtype=mx.bfloat16)
        oref = mx.fast.scaled_dot_product_attention(
            qn, mx.concatenate([kn, zeros], axis=2), mx.concatenate([vn, zeros], axis=2), scale=d**-0.5, mask=m_n
        )
        mx.eval(onax, oref)
        diff = mx.max(mx.abs(onax.astype(mx.float32) - oref.astype(mx.float32))).item()
        assert diff < 4e-2, f"NAX mismatch for ({ql},{kl},{sliding}): {diff}"


def test_moe_kernels() -> None:
    mx.random.seed(44)
    x = mx.random.normal((1, 4, 2304), dtype=mx.bfloat16)
    gw = mx.random.normal((128, 2304), dtype=mx.float32)
    bias = mx.random.normal((128,), dtype=mx.float32)
    idx_k, wts_k = route_decode(x, gw, bias, 8, 8.0)
    idx_r, wts_r = _route(x, gw, bias, 8, 8.0)
    mx.eval(idx_k, wts_k, idx_r, wts_r)
    assert mx.array_equal(idx_k, idx_r).item()
    assert mx.max(mx.abs(wts_k - wts_r)).item() < 1e-5

    gu = mx.random.normal((32, 2 * 1152), dtype=mx.bfloat16)
    act_k = softcapped_swiglu_fused(gu, 1152, 4.0, 25.0)
    act_r = _softcapped_swiglu(gu[..., 1152:], gu[..., :1152], 4.0, 25.0)
    mx.eval(act_k, act_r)
    assert mx.max(mx.abs(act_k.astype(mx.float32) - act_r.astype(mx.float32))).item() < 2e-2

    y_sorted = mx.random.normal((32, 2304), dtype=mx.bfloat16)
    perm = mx.random.permutation(32).astype(mx.uint32)
    wts = mx.random.normal((4, 8), dtype=mx.float32)
    c_k = combine_routes(y_sorted, perm, wts)
    c_r = _combine_routes(y_sorted[perm].reshape(4, 8, 2304), wts)
    mx.eval(c_k, c_r)
    assert mx.max(mx.abs(c_k.astype(mx.float32) - c_r.astype(mx.float32))).item() < 2e-2

    # Phase 1c fused 1-token combine_routes + mlp_sconv + residual
    y1 = mx.random.normal((8, 2304), dtype=mx.bfloat16)
    w1 = mx.random.normal((1, 1, 8), dtype=mx.float32)
    st1 = mx.random.normal((1, 3, 2304), dtype=mx.float32)
    cw1 = mx.random.normal((2304, 4, 1), dtype=mx.float32)
    res1 = mx.random.normal((1, 1, 2304), dtype=mx.float32)
    out_cs, ns_cs = combine_routes_sconv_1tok(y1, w1, st1, cw1, res1)
    comb_ref = combine_routes(y1, mx.arange(8, dtype=mx.uint32), w1.reshape(1, 8)).reshape(1, 1, 2304)
    out_ref, ns_ref = short_conv(comb_ref, st1, cw1, residual=res1, out_dtype=mx.bfloat16)
    mx.eval(out_cs, ns_cs, out_ref, ns_ref)
    assert mx.max(mx.abs(out_cs.astype(mx.float32) - out_ref.astype(mx.float32))).item() < 3e-2
    assert mx.max(mx.abs(ns_cs - ns_ref)).item() < 1e-4


def test_phase1c_attention_1pass_and_conv_prep() -> None:
    mx.random.seed(55)
    h, kv, d, d_rel, rel_ext = 24, 8, 128, 16, 1024
    nq, ng, nr, ns, nk, nv = h * d, h * d, h * d_rel, h, kv * d, kv * d
    o1, o2, o3, os_, o4 = nq, nq + ng, nq + ng + nr, nq + ng + nr + h, nq + ng + nr + h + nk

    # 1. swa_sconv_attn_prep_1tok (both fused-in-y KV and separate k_raw/v_raw)
    y_full = mx.random.normal((1, 1, o4 + nv), dtype=mx.bfloat16)
    k_st = mx.random.normal((1, 3, nk), dtype=mx.float32)
    v_st = mx.random.normal((1, 3, nv), dtype=mx.float32)
    k_cw = mx.random.normal((nk, 4, 1), dtype=mx.float32)
    v_cw = mx.random.normal((nv, 4, 1), dtype=mx.float32)
    qs = mx.random.normal((h, d), dtype=mx.bfloat16)
    rs = mx.random.normal((h, d_rel), dtype=mx.bfloat16)

    q_y, k_y, v_y, r_y, kns_y, vns_y = swa_sconv_attn_prep_1tok(
        y_full, None, None, k_st, k_cw, v_st, v_cw, qs, rs, o2, h, kv, d_rel, 22.6274, 8.0, 1e-6, o_k=os_, o_v=o4
    )
    q_s, k_s, v_s, r_s, kns_s, vns_s = swa_sconv_attn_prep_1tok(
        y_full[..., :os_], y_full[..., os_:o4], y_full[..., o4 : o4 + nv],
        k_st, k_cw, v_st, v_cw, qs, rs, o2, h, kv, d_rel, 22.6274, 8.0, 1e-6,
    )
    kc_r, kns_r = short_conv(y_full[..., os_:o4], k_st, k_cw)
    vc_r, vns_r = short_conv(y_full[..., o4 : o4 + nv], v_st, v_cw)
    q_r, k_r, v_r, r_r = attn_prep(y_full, kc_r, vc_r, qs, rs, o2, h, kv, d_rel, 22.6274, 8.0, 1e-6)
    mx.eval(q_y, k_y, v_y, r_y, kns_y, vns_y, q_s, k_s, v_s, r_s, kns_s, vns_s, q_r, k_r, v_r, r_r, kns_r, vns_r)
    for got, ref in ((q_y, q_r), (k_y, k_r), (v_y, v_r), (r_y, r_r), (q_s, q_r), (k_s, k_r), (v_s, v_r), (r_s, r_r)):
        assert mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item() < 3e-2
    assert mx.max(mx.abs(kns_y - kns_r)).item() < 1e-4
    assert mx.max(mx.abs(vns_y - vns_r)).item() < 1e-4
    assert mx.max(mx.abs(kns_s - kns_r)).item() < 1e-4
    assert mx.max(mx.abs(vns_s - vns_r)).item() < 1e-4

    # 2. ring_decode_attention_1pass_gated (partial & wrapped, o_sink in y & explicit sinks)
    rel_proj = mx.random.normal((d_rel, rel_ext), dtype=mx.bfloat16)
    rel_t = mx.contiguous(rel_proj.T)
    for prefill_len in (25, 1100):
        ring = SinkRingKVCache(1024)
        ring.update_and_fetch_chrono_with_sink(
            mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16),
            mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16),
        )
        y1 = mx.random.normal((1, 1, os_), dtype=mx.bfloat16)
        q1 = mx.random.normal((1, h, 1, d), dtype=mx.bfloat16)
        k1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        v1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        r1 = mx.random.normal((1, 1, h, d_rel), dtype=mx.bfloat16)
        sinks1 = y1[..., o3:os_].transpose(0, 2, 1)

        k_buf, v_buf, oldest, n = ring.update_and_fetch_ring_with_sink(k1, v1)
        out_2p = ring_decode_attention_gated(q1, k_buf, v_buf, n, oldest, 1024, r1, rel_t, sinks1, y1, o1)
        out_1p_y = ring_decode_attention_1pass_gated(q1, k_buf, v_buf, n, oldest, 1024, r1, rel_t, y1, o1, o_sink=o3)
        out_1p_s = ring_decode_attention_1pass_gated(q1, k_buf, v_buf, n, oldest, 1024, r1, rel_t, y1, o1, o_sink=-1, sinks=sinks1)
        mx.eval(out_2p, out_1p_y, out_1p_s)
        assert mx.max(mx.abs(out_1p_y.astype(mx.float32) - out_2p.astype(mx.float32))).item() < 3e-2
        assert mx.max(mx.abs(out_1p_s.astype(mx.float32) - out_2p.astype(mx.float32))).item() < 3e-2

    # 3. full_decode_attention_1pass_gated (n=17, n=400) & full_decode_attention_gated with o_sink (n=1200)
    for n_ctx in (17, 400, 1200):
        skv = SinkKVCache()
        skv.update_and_fetch_with_sink(
            mx.random.normal((1, kv, n_ctx, d), dtype=mx.bfloat16),
            mx.random.normal((1, kv, n_ctx, d), dtype=mx.bfloat16),
        )
        y1 = mx.random.normal((1, 1, os_), dtype=mx.bfloat16)
        q1 = mx.random.normal((1, h, 1, d), dtype=mx.bfloat16)
        k1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        v1 = mx.random.normal((1, kv, 1, d), dtype=mx.bfloat16)
        r1 = mx.random.normal((1, 1, h, d_rel), dtype=mx.bfloat16)
        sinks1 = y1[..., o3:os_].transpose(0, 2, 1)

        k_all, v_all = skv.update_and_fetch_with_sink(k1, v1)
        out_ref = full_decode_attention_gated(q1, k_all, v_all, skv.offset, r1, rel_t, sinks1, y1, o1)
        if skv.offset <= 512:
            out_test = full_decode_attention_1pass_gated(q1, k_all, v_all, skv.offset, r1, rel_t, y1, o1, o_sink=o3)
        else:
            out_test = full_decode_attention_gated(q1, k_all, v_all, skv.offset, r1, rel_t, None, y1, o1, o_sink=o3)
        mx.eval(out_ref, out_test)
        assert mx.max(mx.abs(out_test.astype(mx.float32) - out_ref.astype(mx.float32))).item() < 3e-2


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists(),
    reason="Local 3-bit weights required",
)
def test_real_model_fused_vs_unfused_parity() -> None:
    """Verify full fused Phase 1 model matches unfused Phase 0 model on real weights."""
    prompt_text_fn = lambda b: b.tokenizer.encode(
        render_chat_prompt(
            b.chat_template,
            [{"role": "user", "content": "請簡述 Apple M5 Unified Memory 優勢。"}],
            reasoning_effort="none",
        )
    ).ids

    b_ref = load_bundle(DEFAULT_MODEL_REPO, runtime=RuntimeConfig(use_fused_kernels=False))
    ids = prompt_text_fn(b_ref)
    c_ref = b_ref.model.make_cache()
    l_ref = b_ref.model(mx.array([ids[:-3]], dtype=mx.int32), cache=c_ref, last_only=True)
    for tid in ids[-3:]:
        l_ref = b_ref.model(mx.array([[tid]], dtype=mx.int32), cache=c_ref, last_only=True)
    mx.eval(l_ref)
    ref_vec = l_ref[0, -1].astype(mx.float32)
    mx.eval(ref_vec)
    del b_ref, c_ref, l_ref
    mx.clear_cache()

    b_fused = load_bundle(DEFAULT_MODEL_REPO, runtime=RuntimeConfig(use_fused_kernels=True))
    c_fused = b_fused.model.make_cache()
    l_fused = b_fused.model(mx.array([ids[:-3]], dtype=mx.int32), cache=c_fused, last_only=True)
    for tid in ids[-3:]:
        l_fused = b_fused.model(mx.array([[tid]], dtype=mx.int32), cache=c_fused, last_only=True)
    mx.eval(l_fused)
    fused_vec = l_fused[0, -1].astype(mx.float32)

    cos = (mx.sum(ref_vec * fused_vec) / (mx.sqrt(mx.sum(ref_vec * ref_vec)) * mx.sqrt(mx.sum(fused_vec * fused_vec)))).item()
    top5_ref = mx.argsort(ref_vec)[-5:].tolist()[::-1]
    top5_fused = mx.argsort(fused_vec)[-5:].tolist()[::-1]
    assert top5_ref == top5_fused, f"Top-5 mismatch: {top5_ref} vs {top5_fused}"
    assert cos > 0.999, f"Cosine similarity too low: {cos}"
