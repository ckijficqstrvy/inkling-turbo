"""Unit tests for HybridPagedKVPool, 0-Copy RadixPrefixTree, TerminalSnapshot, LRU eviction, and DiskKVOffload."""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import pytest

from inkling_turbo.config import LoopConfig, TextConfig
from inkling_turbo.kernels.paged_kv import (
    conv_state_pool_write_slot_inplace,
    paged_k8v4_quantize_and_write,
    ring_extract_ordered,
    ring_write_chunk_inplace,
)
from inkling_turbo.paged_cache import HybridPagedKVPool, KVPoolExhaustedError, PAGE_SIZE


def _tiny_config() -> TextConfig:
    # 6 layers (5 SWA + 1 Global), no loop -> 6 visits total (fast unit tests)
    return TextConfig(
        hidden_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=128,
        d_rel=16,
        rel_extent=128,
        sconv_kernel_size=4,
        loop_config=LoopConfig(core_start=0, core_end=0, num_passes=1),
    )


def _populate_seq_synthetic(pool: HybridPagedKVPool, seq, num_tokens: int, seed: int) -> None:
    """Write deterministic synthetic KV and Conv data for `num_tokens` appended to `seq`."""
    mx.random.seed(seed)
    pool.ensure_pages_for_append(seq, num_tokens)
    start = seq.seq_len
    pids = mx.array([seq.block_table[(start + i) // PAGE_SIZE] for i in range(num_tokens)], dtype=mx.int32)
    sins = mx.array([(start + i) % PAGE_SIZE for i in range(num_tokens)], dtype=mx.int32)

    deps = []
    for g in range(pool.num_global):
        k = mx.random.normal((1, pool.n_kv_glob, num_tokens, pool.head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((1, pool.n_kv_glob, num_tokens, pool.head_dim)).astype(mx.bfloat16)
        deps.append(
            paged_k8v4_quantize_and_write(
                k, v,
                pool.global_k_q[g], pool.global_k_s[g],
                pool.global_v_q[g], pool.global_v_s[g],
                pool.global_p_min[g], pool.global_p_max[g],
                pids, sins, update_bounds=True,
            )
        )
    for s in range(pool.num_swa):
        k = mx.random.normal((1, pool.n_kv_swa, num_tokens, pool.head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((1, pool.n_kv_swa, num_tokens, pool.head_dim)).astype(mx.bfloat16)
        ks_p = pool.swa_k_s[s] if pool.swa_k_s is not None else None
        vs_p = pool.swa_v_s[s] if pool.swa_v_s is not None else None
        deps.append(
            ring_write_chunk_inplace(
                pool.swa_k[s], pool.swa_v[s], k, v,
                seq.slot_id, start % pool.window, pool.window,
                k_s_pool=ks_p, v_s_pool=vs_p,
            )
        )
    for v_idx in range(pool.num_visits):
        for cidx in range(4):
            ch = pool.conv_pools[v_idx][cidx].shape[2]
            st = mx.random.normal((1, 3, ch)).astype(mx.float32)
            deps.append(conv_state_pool_write_slot_inplace(pool.conv_pools[v_idx][cidx], seq.slot_id, st))
    mx.eval(*deps)
    seq.seq_len += num_tokens


@pytest.mark.parametrize("swa_dtype", ["bf16", "int8"])
def test_radix_zero_copy_sharing_and_exact_restore(swa_dtype: str):
    cfg = _tiny_config()
    pool = HybridPagedKVPool(cfg, max_slots=4, num_global_pages=32, swa_kv_dtype=swa_dtype)

    shared_sys = list(range(100, 100 + 128))  # 2 exact pages (128 tokens = window!)
    prompt_a = shared_sys + [901, 902, 903]
    seq_a = pool.create_sequence(prompt_a)
    assert seq_a.cache_hit_type == "miss" and seq_a.seq_len == 0

    # Prefill aligned prefix (128 tokens) and commit boundary
    _populate_seq_synthetic(pool, seq_a, 128, seed=11)
    node = pool.commit_prefix_boundary(seq_a, shared_sys, capture_snapshot=True)
    assert node is not None and node.snapshot is not None
    shared_pages = list(seq_a.block_table[:2])

    # Snapshot expected SWA + Conv at seq_a before releasing
    ref_ek, ref_ev = ring_extract_ordered(
        pool.swa_k[0], pool.swa_v[0], seq_a.slot_id, 128, 0, pool.window, mx.bfloat16,
        k_s_pool=pool.swa_k_s[0] if pool.swa_k_s else None,
        v_s_pool=pool.swa_v_s[0] if pool.swa_v_s else None,
    )
    ref_conv = mx.array(pool.conv_pools[0][2][seq_a.slot_id : seq_a.slot_id + 1])
    mx.eval(ref_ek, ref_ev, ref_conv)

    # Now launch 3 MORE concurrent agents with the SAME 128-token prefix while seq_a is STILL RUNNING!
    seq_b = pool.create_sequence(shared_sys + [1001, 1002])
    seq_c = pool.create_sequence(shared_sys + [2001, 2002, 2003, 2004])
    seq_d = pool.create_sequence(shared_sys + [3001])

    for sq in (seq_b, seq_c, seq_d):
        assert sq.cache_hit_type == "radix_ram"
        assert sq.cached_tokens == 128
        assert sq.seq_len == 128
        # 0-Copy verification: EXACT same physical pages!
        assert sq.block_table[:2] == shared_pages
        ek, ev = ring_extract_ordered(
            pool.swa_k[0], pool.swa_v[0], sq.slot_id, 128, 0, pool.window, mx.bfloat16,
            k_s_pool=pool.swa_k_s[0] if pool.swa_k_s else None,
            v_s_pool=pool.swa_v_s[0] if pool.swa_v_s else None,
        )
        cv = pool.conv_pools[0][2][sq.slot_id : sq.slot_id + 1]
        mx.eval(ek, ev, cv)
        tol = 0.0 if swa_dtype == "bf16" else 0.08
        assert float(mx.max(mx.abs(ek.astype(mx.float32) - ref_ek.astype(mx.float32))).item()) <= tol
        assert float(mx.max(mx.abs(cv - ref_conv)).item()) == 0.0

    # Refcount must equal 4 (all 4 active sequences pinning the 2 shared pages!)
    assert seq_a.radix_nodes[0].refcount == 4
    assert seq_a.radix_nodes[1].refcount == 4
    assert pool.used_pages == 2  # ZERO duplicate pages allocated!

    for sq in (seq_a, seq_b, seq_c, seq_d):
        pool.release_sequence(sq)

    assert pool.active_slots == 0
    assert pool.pinned_pages() == 0
    assert pool.used_pages == 2  # Retained in Radix cache until eviction!


def test_terminal_snapshot_exact_multiturn_and_eviction_pressure():
    cfg = _tiny_config()
    # Tight pool: only 16 Global pages total!
    pool = HybridPagedKVPool(cfg, max_slots=3, num_global_pages=16, swa_kv_dtype="bf16")

    # Turn 1 ends at 150 tokens (2 full pages + 22 remainder tokens -> non-64-aligned!)
    turn1_tokens = list(range(1000, 1150))
    s1 = pool.create_sequence(turn1_tokens)
    _populate_seq_synthetic(pool, s1, 150, seed=55)
    ref_conv = mx.array(pool.conv_pools[2][3][s1.slot_id : s1.slot_id + 1])
    ref_tail_kq = mx.array(pool.global_k_q[0][s1.block_table[2]])
    mx.eval(ref_conv, ref_tail_kq)
    full_pages_t1 = list(s1.block_table[:2])

    pool.commit_sequence_turn(s1, turn1_tokens)
    pool.release_sequence(s1)

    # Turn 2 extends Turn 1 by 25 tokens -> MUST hit exact 150-token TerminalSnapshot!
    turn2_tokens = turn1_tokens + list(range(5000, 5025))
    s2 = pool.create_sequence(turn2_tokens)
    assert s2.cache_hit_type == "terminal_ram"
    assert s2.cached_tokens == 150
    assert s2.seq_len == 150
    assert s2.block_table[:2] == full_pages_t1  # 0-Copy full pages
    assert s2.radix_nodes[2] is None  # Private writable tail page!
    # Tail page contents match Turn 1's partial page bit-for-bit
    assert float(mx.max(mx.abs(pool.global_k_q[0][s2.block_table[2]].astype(mx.float32) - ref_tail_kq.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(pool.conv_pools[2][3][s2.slot_id : s2.slot_id + 1] - ref_conv)).item()) == 0.0
    pool.release_sequence(s2)

    # Now flood the 16-page pool with unpinned prefixes to trigger LRU eviction!
    for k in range(10):
        toks = [k * 10000 + i for i in range(256)]  # 4 pages each
        sq = pool.create_sequence(toks)
        _populate_seq_synthetic(pool, sq, 256, seed=200 + k)
        pool.commit_prefix_boundary(sq, toks, capture_snapshot=True)
        pool.release_sequence(sq)

    assert pool.evicted_pages > 0
    assert pool.active_slots == 0
    assert pool.used_pages <= 16

    # Pin all 16 pages across 2 active sequences and verify clean KVPoolExhaustedError without slot leak
    sa = pool.create_sequence([70000 + i for i in range(10)])
    pool.ensure_pages_for_append(sa, 10 * PAGE_SIZE)
    sb = pool.create_sequence([80000 + i for i in range(10)])
    pool.ensure_pages_for_append(sb, 6 * PAGE_SIZE)
    assert pool.pinned_pages() == 16
    assert pool.active_slots == 2

    sc = pool.create_sequence([90000 + i for i in range(10)])
    with pytest.raises(KVPoolExhaustedError):
        pool.ensure_pages_for_append(sc, PAGE_SIZE)
    pool.release_sequence(sc)
    pool.release_sequence(sb)
    pool.release_sequence(sa)
    assert pool.active_slots == 0 and pool.pinned_pages() == 0


def test_disk_kv_offload_save_evict_and_reload(tmp_path: Path):
    cfg = _tiny_config()
    pool = HybridPagedKVPool(
        cfg,
        max_slots=2,
        num_global_pages=16,
        swa_kv_dtype="bf16",
        disk_offload_dir=tmp_path / "kv_offload",
        disk_kv_max_gib=1.0,
    )
    try:
        prefix = list(range(300, 300 + 128))  # 2 pages
        s1 = pool.create_sequence(prefix + [999])
        _populate_seq_synthetic(pool, s1, 128, seed=77)
        ref_kq0 = mx.array(pool.global_k_q[0][s1.block_table[0]])
        ref_kq1 = mx.array(pool.global_k_q[0][s1.block_table[1]])
        ref_conv = mx.array(pool.conv_pools[0][0][s1.slot_id : s1.slot_id + 1])
        mx.eval(ref_kq0, ref_kq1, ref_conv)

        pool.commit_prefix_boundary(s1, prefix, capture_snapshot=True)
        pool.release_sequence(s1)

        # Force eviction of ALL RAM radix pages -> triggers async offload to tmp_path!
        reclaimed = pool.clear_prefix_cache()
        assert reclaimed == 2
        assert pool.used_pages == 0

        # Wait briefly for async disk writer thread to flush safetensors file
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and pool.disk_offload.stats()["entries"] == 0:
            time.sleep(0.05)
        assert pool.disk_offload.stats()["entries"] == 1

        # Request with same prefix MUST warm-reload from Disk SSD L2!
        s2 = pool.create_sequence(prefix + [888])
        assert s2.cache_hit_type == "disk"
        assert s2.cached_tokens == 128
        assert s2.seq_len == 128
        assert float(mx.max(mx.abs(pool.global_k_q[0][s2.block_table[0]].astype(mx.float32) - ref_kq0.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(pool.global_k_q[0][s2.block_table[1]].astype(mx.float32) - ref_kq1.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(pool.conv_pools[0][0][s2.slot_id : s2.slot_id + 1] - ref_conv)).item()) == 0.0
        pool.release_sequence(s2)
    finally:
        pool.close()
