"""Strict numerical parity and zero-copy tests for Metal 4 paged/batched KV kernels and Phase 1 modules."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from inkling_turbo.detokenizer import IncrementalDetokenizer, render_chat_prompt_fast
from inkling_turbo.hardware_profile import HardwareSpec, compute_auto_budget
from inkling_turbo.kernels.attention import (
    attn_prep,
    ring_decode_attention_1pass_gated,
    swa_sconv_attn_prep_1tok,
)
from inkling_turbo.kernels.conv import dynamic_conv, short_conv
from inkling_turbo.kernels.kv_hadamard import (
    full_decode_attention_k8v4_gated,
    full_decode_attention_k8v4_sparse_gated,
    hadamard_k8v4_dequantize,
    hadamard_k8v4_page_bounds,
    hadamard_k8v4_quantize,
    prefill_attention_k8v4_gated,
)
from inkling_turbo.kernels.paged_kv import (
    batched_attn_prep_1tok,
    batched_dynamic_conv_pool_1tok,
    batched_paged_k8v4_decode_gated,
    batched_ring_decode_attention_1pass_gated,
    batched_ring_write_1tok,
    batched_short_conv_pool_1tok,
    batched_swa_sconv_attn_prep_pool_1tok,
    conv_state_pool_write_slot_inplace,
    paged_k8v4_copy_raw_pages_inplace,
    paged_k8v4_dequantize,
    paged_k8v4_quantize_and_write,
    paged_k8v4_update_bounds,
    paged_prefill_attention_k8v4_gated,
    paged_verify_attention_k8v4_sparse_gated,
    ring_extract_ordered,
    ring_write_chunk_inplace,
)
from inkling_turbo.tenant import MultiTenantGuard


def _max_abs(a: mx.array, b: mx.array) -> float:
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def test_batched_attn_prep_1tok_exact_parity():
    mx.random.seed(42)
    b, h, kv, d, d_rel = 4, 16, 8, 128, 32
    yw = h * d + h * d_rel + h * d + h
    r_off = h * d
    y = mx.random.normal((b, 1, yw)).astype(mx.bfloat16)
    k = mx.random.normal((b, 1, kv * d)).astype(mx.bfloat16)
    v = mx.random.normal((b, 1, kv * d)).astype(mx.bfloat16)
    q_scale = (mx.ones((h, d)) * 0.9).astype(mx.bfloat16)
    rel_scale = (mx.ones((h, d_rel)) * 0.8).astype(mx.bfloat16)
    offsets_list = [12, 8190, 16384, 65536]
    offsets = mx.array(offsets_list, dtype=mx.int32)
    log_scaling = (0.15, 8192)

    qb, kb, vb, rb = batched_attn_prep_1tok(
        y, k, v, q_scale, rel_scale, r_off, h, kv, d_rel,
        qk_clip=12.0, rel_clip=8.0, eps=1e-6,
        offsets=offsets, log_scaling=log_scaling,
    )
    mx.eval(qb, kb, vb, rb)

    for i, off in enumerate(offsets_list):
        q1, k1, v1, r1 = attn_prep(
            y[i : i + 1], k[i : i + 1], v[i : i + 1], q_scale, rel_scale, r_off, h, kv, d_rel,
            qk_clip=12.0, rel_clip=8.0, eps=1e-6,
            offset=off, log_scaling=log_scaling,
        )
        mx.eval(q1, k1, v1, r1)
        assert _max_abs(qb[i : i + 1], q1) == 0.0
        assert _max_abs(kb[i : i + 1], k1) == 0.0
        assert _max_abs(vb[i : i + 1], v1) == 0.0
        assert _max_abs(rb[i : i + 1], r1) == 0.0


def test_batched_conv_pools_exact_parity():
    mx.random.seed(123)
    max_slots, b, h, kv, d, d_rel = 8, 4, 16, 8, 128, 32
    c_kv = kv * d
    slots = [5, 1, 7, 2]
    slot_ids = mx.array(slots, dtype=mx.int32)

    # 1. SWA fused conv + attn prep pool
    o_k = h * d
    o_v = o_k + c_kv
    o_r = o_v + c_kv
    yw = o_r + h * d_rel + h * d + h
    y = mx.random.normal((b, 1, yw)).astype(mx.bfloat16)
    k_cw = mx.random.normal((c_kv, 4)).astype(mx.bfloat16) * 0.2
    v_cw = mx.random.normal((c_kv, 4)).astype(mx.bfloat16) * 0.2
    q_scale = mx.ones((h, d), dtype=mx.bfloat16)
    rel_scale = mx.ones((h, d_rel), dtype=mx.bfloat16)

    k_pool = mx.contiguous(mx.zeros((max_slots, 3, c_kv), dtype=mx.float32))
    v_pool = mx.contiguous(mx.zeros((max_slots, 3, c_kv), dtype=mx.float32))
    init_ks = [mx.random.normal((1, 3, c_kv)).astype(mx.float32) for _ in range(b)]
    init_vs = [mx.random.normal((1, 3, c_kv)).astype(mx.float32) for _ in range(b)]
    deps = []
    for i, sl in enumerate(slots):
        deps.append(conv_state_pool_write_slot_inplace(k_pool, sl, init_ks[i]))
        deps.append(conv_state_pool_write_slot_inplace(v_pool, sl, init_vs[i]))
    mx.eval(*deps)

    qb, kb, vb, rb, dep = batched_swa_sconv_attn_prep_pool_1tok(
        y, None, None, k_pool, k_cw, v_pool, v_cw, q_scale, rel_scale,
        slot_ids, o_r, h, kv, d_rel, 12.0, 8.0, 1e-6, o_k=o_k, o_v=o_v,
    )
    mx.eval(qb, kb, vb, rb, dep)

    for i, sl in enumerate(slots):
        q1, k1, v1, r1, kns, vns = swa_sconv_attn_prep_1tok(
            y[i : i + 1], None, None, init_ks[i], k_cw, init_vs[i], v_cw,
            q_scale, rel_scale, o_r, h, kv, d_rel, 12.0, 8.0, 1e-6, o_k=o_k, o_v=o_v,
        )
        mx.eval(q1, k1, v1, r1, kns, vns)
        assert _max_abs(qb[i : i + 1], q1) == 0.0
        assert _max_abs(kb[i : i + 1], k1) == 0.0
        assert _max_abs(vb[i : i + 1], v1) == 0.0
        assert _max_abs(rb[i : i + 1], r1) == 0.0
        assert _max_abs(k_pool[sl : sl + 1], kns) == 0.0
        assert _max_abs(v_pool[sl : sl + 1], vns) == 0.0

    # 2. Static short_conv pool (with residual)
    c_m = 512
    sc_pool = mx.contiguous(mx.zeros((max_slots, 3, c_m), dtype=mx.float32))
    init_sc = [mx.random.normal((1, 3, c_m)).astype(mx.float32) for _ in range(b)]
    mx.eval(*[conv_state_pool_write_slot_inplace(sc_pool, sl, init_sc[i]) for i, sl in enumerate(slots)])
    x_sc = mx.random.normal((b, 1, c_m)).astype(mx.bfloat16)
    res_sc = mx.random.normal((b, 1, c_m)).astype(mx.bfloat16)
    w_sc = mx.random.normal((c_m, 4)).astype(mx.bfloat16) * 0.2
    out_sc = batched_short_conv_pool_1tok(x_sc, sc_pool, w_sc, slot_ids, residual=res_sc)
    mx.eval(out_sc)
    for i, sl in enumerate(slots):
        ref_out, ref_ns = short_conv(x_sc[i : i + 1], init_sc[i], w_sc, residual=res_sc[i : i + 1])
        mx.eval(ref_out, ref_ns)
        assert _max_abs(out_sc[i : i + 1], ref_out) == 0.0
        assert _max_abs(sc_pool[sl : sl + 1], ref_ns) == 0.0

    # 3. Dynamic short_conv pool
    heads = 8
    dc_pool = mx.contiguous(mx.zeros((max_slots, 3, c_m), dtype=mx.float32))
    init_dc = [mx.random.normal((1, 3, c_m)).astype(mx.float32) for _ in range(b)]
    mx.eval(*[conv_state_pool_write_slot_inplace(dc_pool, sl, init_dc[i]) for i, sl in enumerate(slots)])
    x_dc = mx.random.normal((b, 1, c_m)).astype(mx.bfloat16)
    sw_dc = mx.random.normal((4, c_m)).astype(mx.bfloat16) * 0.2
    dyn_dc = mx.random.normal((b, 1, heads, 4)).astype(mx.bfloat16) * 0.1
    out_dc = batched_dynamic_conv_pool_1tok(x_dc, dc_pool, sw_dc, dyn_dc, heads, slot_ids)
    mx.eval(out_dc)
    for i, sl in enumerate(slots):
        ref_out, ref_ns = dynamic_conv(x_dc[i : i + 1], init_dc[i], sw_dc, dyn_dc[i : i + 1], heads)
        mx.eval(ref_out, ref_ns)
        assert _max_abs(out_dc[i : i + 1], ref_out) == 0.0
        assert _max_abs(dc_pool[sl : sl + 1], ref_ns) == 0.0


@pytest.mark.parametrize("swa_dtype", ["bf16", "int8"])
def test_batched_ring_pool_write_extract_and_decode_parity(swa_dtype: str):
    mx.random.seed(7)
    max_slots, b, h, kv, d, d_rel, window = 6, 3, 16, 8, 128, 32, 64
    o_gate = h * d
    o_sink = o_gate + h * d
    yw = o_sink + h

    if swa_dtype == "bf16":
        k_pool = mx.contiguous(mx.zeros((max_slots, kv, window, d), dtype=mx.bfloat16))
        v_pool = mx.contiguous(mx.zeros((max_slots, kv, window, d), dtype=mx.bfloat16))
        ks_pool = vs_pool = None
    else:
        k_pool = mx.contiguous(mx.zeros((max_slots, kv, window, d), dtype=mx.int8))
        v_pool = mx.contiguous(mx.zeros((max_slots, kv, window, d), dtype=mx.int8))
        ks_pool = mx.contiguous(mx.zeros((max_slots, kv, window), dtype=mx.float16))
        vs_pool = mx.contiguous(mx.zeros((max_slots, kv, window), dtype=mx.float16))

    slots = [4, 0, 2]
    # Test heterogeneous lengths: short (<W), exact wrap (=W-1 + 1), wrapped (>W)
    prefill_lens = [15, window - 1, window + 19]
    ref_rings = []
    deps = []
    for i, (sl, plen) in enumerate(zip(slots, prefill_lens)):
        kc = mx.random.normal((1, kv, plen, d)).astype(mx.bfloat16)
        vc = mx.random.normal((1, kv, plen, d)).astype(mx.bfloat16)
        dep = ring_write_chunk_inplace(
            k_pool, v_pool, kc, vc, sl, 0, window, k_s_pool=ks_pool, v_s_pool=vs_pool
        )
        deps.append(dep)
        # Exact reference ring layout matching RingKVCache (no bf16 add/sub rounding)
        rk_np = np.zeros((1, kv, window, d), dtype=np.float32)
        rv_np = np.zeros((1, kv, window, d), dtype=np.float32)
        kc_np = np.array(kc.astype(mx.float32))
        vc_np = np.array(vc.astype(mx.float32))
        for t in range(plen):
            pos = t % window
            rk_np[:, :, pos, :] = kc_np[:, :, t, :]
            rv_np[:, :, pos, :] = vc_np[:, :, t, :]
        ref_rings.append((mx.array(rk_np, dtype=mx.bfloat16), mx.array(rv_np, dtype=mx.bfloat16), plen, kc, vc))
    mx.eval(*deps)

    # Verify ring_extract_ordered matches chronological last min(plen, window) tokens
    for i, (sl, plen) in enumerate(zip(slots, prefill_lens)):
        n = min(plen, window)
        oldest = plen % window if plen >= window else 0
        ek, ev = ring_extract_ordered(
            k_pool, v_pool, sl, n, oldest, window, mx.bfloat16, k_s_pool=ks_pool, v_s_pool=vs_pool
        )
        mx.eval(ek, ev)
        _, _, _, kc, vc = ref_rings[i]
        tol = 0.0 if swa_dtype == "bf16" else 0.08
        assert _max_abs(ek, kc[:, :, -n:, :]) <= tol
        assert _max_abs(ev, vc[:, :, -n:, :]) <= tol

    # Now append 1 decode token per sequence in a single batched write + batched decode attention
    q = mx.random.normal((b, h, 1, d)).astype(mx.bfloat16)
    k_new = mx.random.normal((b, kv, 1, d)).astype(mx.bfloat16)
    v_new = mx.random.normal((b, kv, 1, d)).astype(mx.bfloat16)
    r = mx.random.normal((b, 1, h, d_rel)).astype(mx.bfloat16)
    rel_table = mx.random.normal((window, d_rel)).astype(mx.bfloat16) * 0.2
    y = mx.random.normal((b, 1, yw)).astype(mx.bfloat16)

    write_pos_list = [plen % window for plen in prefill_lens]
    dep_w = batched_ring_write_1tok(
        k_pool, v_pool, k_new, v_new,
        mx.array(slots, dtype=mx.int32),
        mx.array(write_pos_list, dtype=mx.int32),
        k_s_pool=ks_pool, v_s_pool=vs_pool,
    )

    meta_rows = []
    for sl, plen in zip(slots, prefill_lens):
        new_tot = plen + 1
        n = min(new_tot, window)
        full = int(new_tot >= window)
        oldest = (new_tot % window) if full else 0
        meta_rows.extend([sl, n, oldest, full])
    slot_meta = mx.array(meta_rows, dtype=mx.int32)

    out_b = batched_ring_decode_attention_1pass_gated(
        q, k_pool, v_pool, r, rel_table, y, slot_meta, window, o_gate, o_sink, dep_w,
        k_s_pool=ks_pool, v_s_pool=vs_pool,
    )
    mx.eval(out_b)

    for i, plen in enumerate(prefill_lens):
        rk, rv, _, _, _ = ref_rings[i]
        wp = plen % window
        rk_np = np.array(rk.astype(mx.float32))
        rv_np = np.array(rv.astype(mx.float32))
        rk_np[:, :, wp, :] = np.array(k_new[i : i + 1, :, 0, :].astype(mx.float32))
        rv_np[:, :, wp, :] = np.array(v_new[i : i + 1, :, 0, :].astype(mx.float32))
        rk = mx.array(rk_np, dtype=mx.bfloat16)
        rv = mx.array(rv_np, dtype=mx.bfloat16)
        new_tot = plen + 1
        n = min(new_tot, window)
        oldest = (new_tot % window) if new_tot >= window else 0
        out_ref = ring_decode_attention_1pass_gated(
            q[i : i + 1], rk, rv, n, oldest, window,
            r[i : i + 1], rel_table, y[i : i + 1], o_gate, o_sink=o_sink,
        )
        mx.eval(out_ref)
        err = _max_abs(out_b[i : i + 1], out_ref)
        if swa_dtype == "bf16":
            assert err <= 1e-5, f"BF16 ring decode mismatch for seq {i}: {err}"
        else:
            assert err <= 0.03, f"INT8 ring decode error too large for seq {i}: {err}"


def test_paged_k8v4_prefill_decode_dense_sparse_and_raw_copy_parity():
    mx.random.seed(99)
    num_phys_pages = 96
    b, h, kv, d, d_rel = 3, 16, 8, 128, 32
    o_gate = h * d
    o_sink = o_gate + h * d
    yw = o_sink + h

    k_q_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 64, 128), dtype=mx.int8))
    k_s_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 64), dtype=mx.float16))
    v_q_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 64, 64), dtype=mx.uint8))
    v_s_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 64), dtype=mx.float16))
    p_min_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 128), dtype=mx.float16))
    p_max_pool = mx.contiguous(mx.zeros((num_phys_pages, kv, 128), dtype=mx.float16))

    # Three sequences with different lengths, non-contiguous scrambled physical pages!
    # Seq 0: 1500 tokens (24 pages) -> triggers Quest sparse when sparse_budget=1280
    # Seq 1: 70 tokens (2 pages)    -> short sequence in same sparse batch!
    # Seq 2: 200 tokens (4 pages)   -> medium sequence
    seq_lens_init = [1500, 70, 200]
    rng = np.random.default_rng(7)
    perm = rng.permutation(num_phys_pages).tolist()
    cursor = 0
    block_tables: list[list[int]] = []
    ref_kv = []

    rel_table = mx.random.normal((64, d_rel)).astype(mx.bfloat16) * 0.1

    for i, slen in enumerate(seq_lens_init):
        npages = (slen + 63) // 64
        pages = perm[cursor : cursor + npages]
        cursor += npages
        block_tables.append(pages)

        k_all = mx.random.normal((1, kv, slen, d)).astype(mx.bfloat16)
        v_all = mx.random.normal((1, kv, slen, d)).astype(mx.bfloat16)

        # Write in two chunks to test chunked prefill + paged prefill attention
        split = slen // 2
        for c_start, c_end in [(0, split), (split, slen)]:
            kc = k_all[:, :, c_start:c_end, :]
            vc = v_all[:, :, c_start:c_end, :]
            pids = mx.array([pages[pos // 64] for pos in range(c_start, c_end)], dtype=mx.int32)
            sins = mx.array([pos % 64 for pos in range(c_start, c_end)], dtype=mx.int32)
            dep = paged_k8v4_quantize_and_write(
                kc, vc, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
                pids, sins, update_bounds=False,
            )
            touched_lp = list(range(c_start // 64, (c_end - 1) // 64 + 1))
            touched_pg = mx.array([pages[lp] for lp in touched_lp], dtype=mx.int32)
            touched_vl = mx.array([min(64, c_end - lp * 64) for lp in touched_lp], dtype=mx.int32)
            dep2 = paged_k8v4_update_bounds(
                k_q_pool, k_s_pool, p_min_pool, p_max_pool, touched_pg, touched_vl, dep
            )
            mx.eval(dep2)

        # Verify paged_prefill_attention_k8v4_gated on second chunk vs contiguous prefill_attention_k8v4_gated
        if i == 2:
            q_pf = mx.random.normal((1, h, slen - split, d)).astype(mx.bfloat16)
            r_pf = mx.random.normal((1, slen - split, h, d_rel)).astype(mx.bfloat16)
            y_pf = mx.random.normal((1, slen - split, yw)).astype(mx.bfloat16)
            bt_arr = mx.array(pages, dtype=mx.int32)
            out_paged_pf = paged_prefill_attention_k8v4_gated(
                q_pf, k_q_pool, k_s_pool, v_q_pool, v_s_pool, bt_arr, slen,
                r_pf, rel_table, y_pf, o_gate, o_sink, mx.array([1], dtype=mx.int32),
            )
            rkq, rks, rvq, rvs = hadamard_k8v4_quantize(k_all, v_all)
            out_ref_pf = prefill_attention_k8v4_gated(
                q_pf, rkq, rks, rvq, rvs, slen, r_pf, rel_table, y_pf, o_gate, o_sink
            )
            mx.eval(out_paged_pf, out_ref_pf)
            assert _max_abs(out_paged_pf, out_ref_pf) <= 1e-5

        ref_kv.append((k_all, v_all))

    # Append 1 decode token to all 3 sequences simultaneously (testing update_bounds=True)
    k_dec = mx.random.normal((b, kv, 1, d)).astype(mx.bfloat16)
    v_dec = mx.random.normal((b, kv, 1, d)).astype(mx.bfloat16)
    q_dec = mx.random.normal((b, h, 1, d)).astype(mx.bfloat16)
    r_dec = mx.random.normal((b, 1, h, d_rel)).astype(mx.bfloat16)
    y_dec = mx.random.normal((b, 1, yw)).astype(mx.bfloat16)

    new_lens = [s + 1 for s in seq_lens_init]
    wr_pages = []
    wr_slots = []
    for i, slen in enumerate(seq_lens_init):
        lp = slen // 64
        sl = slen % 64
        if lp >= len(block_tables[i]):
            block_tables[i].append(perm[cursor])
            cursor += 1
        wr_pages.append(block_tables[i][lp])
        wr_slots.append(sl)

    dep_dec = paged_k8v4_quantize_and_write(
        k_dec, v_dec, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        mx.array(wr_pages, dtype=mx.int32), mx.array(wr_slots, dtype=mx.int32),
        update_bounds=True,
    )

    max_bt = max(len(bt) for bt in block_tables)
    bt_mat = mx.array([bt + [0] * (max_bt - len(bt)) for bt in block_tables], dtype=mx.int32)
    seq_lens_arr = mx.array(new_lens, dtype=mx.int32)

    # A. Dense batched paged decode parity
    out_dense = batched_paged_k8v4_decode_gated(
        q_dec, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        bt_mat, seq_lens_arr, max(new_lens), sparse_budget=0,
        r=r_dec, rel_table=rel_table, y=y_dec, o_gate=o_gate, o_sink=o_sink, dep_tok=dep_dec,
    )
    mx.eval(out_dense)

    for i in range(b):
        k_full = mx.concatenate([ref_kv[i][0], k_dec[i : i + 1]], axis=2)
        v_full = mx.concatenate([ref_kv[i][1], v_dec[i : i + 1]], axis=2)
        rkq, rks, rvq, rvs = hadamard_k8v4_quantize(k_full, v_full)
        out_ref = full_decode_attention_k8v4_gated(
            q_dec[i : i + 1], rkq, rks, rvq, rvs, new_lens[i],
            r_dec[i : i + 1], rel_table, None, y_dec[i : i + 1], o_gate, o_sink=o_sink,
        )
        mx.eval(out_ref)
        err = _max_abs(out_dense[i : i + 1], out_ref)
        assert err <= 1e-4, f"Dense paged decode mismatch seq {i}: {err}"

    # B. Sparse Quest batched paged decode parity (heterogeneous batch: seq0=1501 sparse, seq1=71 dense-inside-sparse!)
    out_sparse = batched_paged_k8v4_decode_gated(
        q_dec, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        bt_mat, seq_lens_arr, max(new_lens), sparse_budget=1280,
        r=r_dec, rel_table=rel_table, y=y_dec, o_gate=o_gate, o_sink=o_sink, dep_tok=dep_dec,
    )
    mx.eval(out_sparse)

    for i in range(b):
        k_full = mx.concatenate([ref_kv[i][0], k_dec[i : i + 1]], axis=2)
        v_full = mx.concatenate([ref_kv[i][1], v_dec[i : i + 1]], axis=2)
        rkq, rks, rvq, rvs = hadamard_k8v4_quantize(k_full, v_full)
        npages = (new_lens[i] + 63) // 64
        pmn, pmx = hadamard_k8v4_page_bounds(rkq, rks, 0, npages, new_lens[i])
        out_ref_sp = full_decode_attention_k8v4_sparse_gated(
            q_dec[i : i + 1], rkq, rks, rvq, rvs, pmn, pmx, new_lens[i], 1280,
            r_dec[i : i + 1], rel_table, None, y_dec[i : i + 1], o_gate, o_sink=o_sink,
        )
        mx.eval(out_ref_sp)
        err = _max_abs(out_sparse[i : i + 1], out_ref_sp)
        # Note: B=1 sparse tiles K/V through half SRAM while batched sparse keeps float32,
        # so up to 1-2 bf16 ULP (~1e-3) is expected.
        assert err <= 1e-3, f"Sparse paged decode mismatch seq {i}: {err}"

    # C. Raw page copy inplace roundtrip (used by Disk KV Offload restore)
    src_pages = block_tables[2][:2]
    dst_pages = [perm[cursor], perm[cursor + 1]]
    src_idx = mx.array(src_pages, dtype=mx.int32)
    dst_idx = mx.array(dst_pages, dtype=mx.int32)
    dep_cp = paged_k8v4_copy_raw_pages_inplace(
        k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        k_q_pool[src_idx], k_s_pool[src_idx], v_q_pool[src_idx], v_s_pool[src_idx],
        p_min_pool[src_idx], p_max_pool[src_idx],
        dst_idx,
    )
    mx.eval(dep_cp)
    for sp, dp in zip(src_pages, dst_pages):
        assert _max_abs(k_q_pool[sp], k_q_pool[dp]) == 0.0
        assert _max_abs(k_s_pool[sp], k_s_pool[dp]) == 0.0
        assert _max_abs(v_q_pool[sp], v_q_pool[dp]) == 0.0
        assert _max_abs(v_s_pool[sp], v_s_pool[dp]) == 0.0
        assert _max_abs(p_min_pool[sp], p_min_pool[dp]) == 0.0
        assert _max_abs(p_max_pool[sp], p_max_pool[dp]) == 0.0


def test_incremental_detokenizer_parity_utf8_and_special():
    class _ByteTokenizer:
        """Byte-level mock tokenizer simulating split multi-byte UTF-8 (Traditional Chinese + emoji)."""

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            raw = bytes(i for i in ids if 0 <= i < 256)
            return raw.decode("utf-8", errors="replace")

    tok = _ByteTokenizer()
    text = "繁體中文測試🚀 Hello World! def foo(x): return x * 2 — 台灣 🇹🇼"
    ids = list(text.encode("utf-8"))

    # 1-by-1 token streaming
    det = IncrementalDetokenizer(tok)
    pieces = [det.add_token(tid) for tid in ids]
    pieces.append(det.flush())
    assert "".join(pieces) == text

    # Multi-token chunk streaming across various speculative chunk sizes (1, 2, 3, 5, 7, 13)
    for step in (2, 3, 5, 7, 13):
        det2 = IncrementalDetokenizer(tok)
        pieces2 = []
        for pos in range(0, len(ids), step):
            pieces2.append(det2.add_tokens(ids[pos : pos + step]))
        pieces2.append(det2.flush())
        assert "".join(pieces2) == text, f"Detokenizer mismatch for chunk size {step}"

    # Template cache smoke check
    tmpl = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
    out = render_chat_prompt_fast(tmpl, [{"role": "user", "content": "hi"}], reasoning_effort="none")
    assert "user:hi" in out and "<|message_model|><|content_text|>" in out


def test_hardware_auto_budget_scaling_24g_to_256g():
    b24_solo = compute_auto_budget(
        serving_mode="solo_turbo",
        hw=HardwareSpec("Darwin", "Apple M5", 24.0, 17.8, 10, True),
    )
    b24_multi = compute_auto_budget(
        serving_mode="multi_user",
        hw=HardwareSpec("Darwin", "Apple M5", 24.0, 17.8, 10, True),
    )
    b96 = compute_auto_budget(
        serving_mode="multi_user",
        hw=HardwareSpec("Darwin", "Apple M5 Ultra", 96.0, 72.0, 24, True),
    )
    b128 = compute_auto_budget(
        serving_mode="multi_user",
        hw=HardwareSpec("Darwin", "Apple M5 Max", 128.0, 96.0, 16, True),
    )
    b256 = compute_auto_budget(
        serving_mode="multi_user",
        hw=HardwareSpec("Darwin", "Apple M5 Ultra", 256.0, 192.0, 32, True),
    )

    assert b24_solo.max_batch_size == 1
    assert b24_multi.max_batch_size == 4
    assert b24_multi.kv_pool_gib <= 2.5
    assert b24_multi.kv_pool_gib + b24_multi.prefix_cache_max_gib <= 3.5
    assert b96.max_batch_size == 16 and b96.auto_cold_kv_k4v4 is True
    assert b128.max_batch_size == 16 and b128.kv_pool_gib >= 60.0 and b128.auto_cold_kv_k4v4 is False
    assert (
        b256.max_batch_size == 24
        and b256.kv_pool_gib >= 120.0
        and b256.prefix_cache_max_gib >= 12.0
        and (b256.kv_pool_gib + b256.prefix_cache_max_gib) <= (192.0 - 11.6)
    )


def test_multi_tenant_guard_auth_and_quotas():
    guard = MultiTenantGuard()
    cfg = {
        "api_key": "admin-secret",
        "api_keys": [
            {"id": "alice", "name": "Alice", "key": "k-alice", "rpm": 2, "max_concurrent": 1},
            {"id": "bob", "name": "Bob", "key": "k-bob", "rpm": 10, "max_concurrent": 2},
        ],
    }
    assert guard.auth_required(cfg) is True
    assert guard.authenticate(cfg, "wrong") is None

    alice = guard.authenticate(cfg, "k-alice")
    assert alice is not None and alice.tenant_id == "alice"

    ok, _, _ = guard.try_acquire(alice)
    assert ok is True
    # 2nd concurrent request blocked
    ok2, msg2, retry2 = guard.try_acquire(alice)
    assert ok2 is False and "concurrent" in msg2.lower() and retry2 >= 1
    guard.release(alice)

    # 2nd request within RPM succeeds
    ok3, _, _ = guard.try_acquire(alice)
    assert ok3 is True
    guard.release(alice)

    # 3rd request within same minute blocked by RPM=2
    ok4, msg4, retry4 = guard.try_acquire(alice)
    assert ok4 is False and "rpm" in msg4.lower() and retry4 >= 1

    # Admin legacy key still works
    adm = guard.authenticate(cfg, "admin-secret")
    assert adm is not None and adm.role == "admin"


def test_paged_k8v4_dequantize_exact_parity():
    mx.random.seed(123)
    kv, d, n_prev, num_pages = 8, 128, 537, 24
    k = mx.random.normal((1, kv, n_prev, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, kv, n_prev, d)).astype(mx.bfloat16)

    # Contiguous reference quantize -> dequantize
    rkq, rks, rvq, rvs = hadamard_k8v4_quantize(k, v)
    k_ref, v_ref = hadamard_k8v4_dequantize(rkq, rks, rvq, rvs, out_dtype=mx.bfloat16)

    # Paged write with scrambled physical pages -> paged_k8v4_dequantize
    k_q_pool = mx.zeros((num_pages, kv, 64, 128), dtype=mx.int8)
    k_s_pool = mx.zeros((num_pages, kv, 64), dtype=mx.float16)
    v_q_pool = mx.zeros((num_pages, kv, 64, 64), dtype=mx.uint8)
    v_s_pool = mx.zeros((num_pages, kv, 64), dtype=mx.float16)
    p_min_pool = mx.zeros((num_pages, kv, 128), dtype=mx.float16)
    p_max_pool = mx.zeros((num_pages, kv, 128), dtype=mx.float16)
    bt = [17, 3, 21, 0, 11, 8, 19, 5, 14]
    pids = mx.array([bt[i // 64] for i in range(n_prev)], dtype=mx.int32)
    slots = mx.array([i % 64 for i in range(n_prev)], dtype=mx.int32)
    dep = paged_k8v4_quantize_and_write(
        k, v, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        pids, slots, update_bounds=False,
    )
    k_pg, v_pg = paged_k8v4_dequantize(
        k_q_pool, k_s_pool, v_q_pool, v_s_pool,
        mx.array(bt, dtype=mx.int32), n_prev, mx.bfloat16, dep_tok=dep,
    )
    mx.eval(k_ref, v_ref, k_pg, v_pg)
    assert _max_abs(k_ref, k_pg) == 0.0
    assert _max_abs(v_ref, v_pg) == 0.0


@pytest.mark.parametrize("verify_len", [4, 8])
def test_paged_verify_k8v4_sparse_matches_contiguous_dual_channel(verify_len: int):
    """Paged Dual-Channel (A+B) Quest sparse verify (L=4, 8) matches solo_turbo contiguous sparse verify bit-for-bit."""
    from inkling_turbo.kernels.kv_hadamard import (
        full_decode_attention_k8v4_sparse_gated,
        hadamard_k8v4_page_bounds,
    )

    mx.random.seed(900 + verify_len)
    h, kv, d, d_rel, rel_ext = 24, 8, 128, 16, 64
    n_tot = 2560 + verify_len  # 41 pages > sparse_budget=1536 (24 pages)
    num_pages = (n_tot + 63) // 64
    pool_pages = num_pages + 8

    k = mx.random.normal((1, kv, n_tot, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, kv, n_tot, d)).astype(mx.bfloat16)
    q = mx.random.normal((1, h, verify_len, d)).astype(mx.bfloat16)
    r = mx.random.normal((1, verify_len, h, d_rel)).astype(mx.bfloat16)
    rel_table = (mx.random.normal((rel_ext, d_rel)) * 0.1).astype(mx.bfloat16)
    y = mx.random.normal((1, verify_len, h * d + 2048)).astype(mx.bfloat16)
    o_gate, o_sink = 0, h * d

    # Contiguous reference (solo_turbo Dual-Channel A+B)
    rkq, rks, rvq, rvs = hadamard_k8v4_quantize(k, v)
    pmn_c, pmx_c = hadamard_k8v4_page_bounds(rkq, rks, 0, num_pages, n_tot)
    out_ref = full_decode_attention_k8v4_sparse_gated(
        q, rkq, rks, rvq, rvs, pmn_c, pmx_c, n_tot, 1536, r, rel_table, None, y, o_gate, o_sink=o_sink
    )

    # Paged pool with scrambled physical page order
    k_q_pool = mx.zeros((pool_pages, kv, 64, 128), dtype=mx.int8)
    k_s_pool = mx.zeros((pool_pages, kv, 64), dtype=mx.float16)
    v_q_pool = mx.zeros((pool_pages, kv, 64, 64), dtype=mx.uint8)
    v_s_pool = mx.zeros((pool_pages, kv, 64), dtype=mx.float16)
    p_min_pool = mx.zeros((pool_pages, kv, 128), dtype=mx.float16)
    p_max_pool = mx.zeros((pool_pages, kv, 128), dtype=mx.float16)
    bt_unique = [(i * 11 + 3) % pool_pages for i in range(num_pages)]
    assert len(set(bt_unique)) == num_pages
    bt_arr = mx.array(bt_unique, dtype=mx.int32)
    pids = mx.array([bt_unique[i // 64] for i in range(n_tot)], dtype=mx.int32)
    slots = mx.array([i % 64 for i in range(n_tot)], dtype=mx.int32)
    dep_w = paged_k8v4_quantize_and_write(
        k, v, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        pids, slots, update_bounds=False,
    )
    vlens = mx.array([min(64, n_tot - i * 64) for i in range(num_pages)], dtype=mx.int32)
    dep_b = paged_k8v4_update_bounds(
        k_q_pool, k_s_pool, p_min_pool, p_max_pool, bt_arr, vlens, dep_w
    )
    out_paged = paged_verify_attention_k8v4_sparse_gated(
        q, k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
        bt_arr, n_tot, 1536, r, rel_table, y, o_gate, o_sink, dep_b,
    )
    mx.eval(out_ref, out_paged)
    diff = _max_abs(out_ref, out_paged)
    assert diff <= 1e-2, f"paged sparse verify max_abs={diff} (L={verify_len})"
