"""Unit and parity tests for multi-checkpoint PrefixCacheManager and SinkKVCache pre-allocation."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from inkling_turbo import engine_server
from inkling_turbo.cache import ConvStateCache, Inkling2Cache, SinkKVCache, SinkRingKVCache
from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.generate import build_prefill_ranges
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.prefix_cache import (
    IMAGE_TOKEN_ID,
    PrefixCacheManager,
    USER_MSG_TOKEN_ID,
    find_system_prefix_boundary,
)


def _make_dummy_cache(seq_len: int) -> Inkling2Cache:
    visits = []
    for is_ring in (True, False):
        kv = SinkRingKVCache(max_size=16) if is_ring else SinkKVCache()
        if isinstance(kv, SinkKVCache):
            kv.keys = mx.ones((1, 2, seq_len + 16, 8), dtype=mx.bfloat16) * float(seq_len)
            kv.values = mx.ones((1, 2, seq_len + 16, 8), dtype=mx.bfloat16) * float(seq_len)
            kv.offset = seq_len
        else:
            kv.keys = mx.ones((1, 2, 17, 8), dtype=mx.bfloat16)
            kv.values = mx.ones((1, 2, 17, 8), dtype=mx.bfloat16)
            kv.offset = seq_len
            kv._idx = seq_len % 16
        from inkling_turbo.cache import VisitCache

        conv = ConvStateCache(4)
        conv.states[0] = mx.ones((1, 3, 16), dtype=mx.float32)
        conv.offset = seq_len
        visits.append(VisitCache(kv=kv, conv=conv))
    return Inkling2Cache(visits)


def test_find_system_prefix_boundary_and_ranges() -> None:
    prompt = [10] * 600 + [USER_MSG_TOKEN_ID] + [20] * 100
    assert find_system_prefix_boundary(prompt, min_tokens=512) == 600

    # A short question (e.g. "what time is it") must still checkpoint the shared system prefix
    assert find_system_prefix_boundary([10] * 600 + [USER_MSG_TOKEN_ID, 20, 21], min_tokens=512) == 600

    # Too short system prefix -> None
    short = [10] * 100 + [USER_MSG_TOKEN_ID] + [20] * 100
    assert find_system_prefix_boundary(short, min_tokens=512) is None

    # User message after image token -> not eligible before image
    after_img = [10] * 600 + [IMAGE_TOKEN_ID, USER_MSG_TOKEN_ID] + [20] * 100
    assert find_system_prefix_boundary(after_img, min_tokens=512) is None

    # Build prefill ranges splits cleanly at checkpoint_at
    ranges = build_prefill_ranges(0, 5000, 2048, checkpoint_at=2500)
    assert ranges == [(0, 2048), (2048, 2500), (2500, 4548), (4548, 5000)]


def test_sink_kv_reserve_single_allocation() -> None:
    kv = SinkKVCache()
    kv.reserve(1024)
    k = mx.ones((1, 2, 128, 8), dtype=mx.bfloat16)
    v = mx.ones((1, 2, 128, 8), dtype=mx.bfloat16)
    out_k, _ = kv.update_and_fetch_with_sink(k, v)
    assert kv.keys is not None and kv.keys.shape[2] >= 1025
    assert out_k.shape[2] == 129


def test_prefix_cache_zero_copy_sharing_eviction_and_multimodal() -> None:
    mgr = PrefixCacheManager(max_gib=0.01, min_cache_tokens=512)
    sys_ids = list(range(1000, 1600))  # 600 tokens
    p1_ids = sys_ids + list(range(2000, 2100))  # 700 tokens
    p2_ids = p1_ids + list(range(3000, 3100))  # 800 tokens

    c_sys = _make_dummy_cache(600)
    assert mgr.store(sys_ids, c_sys, kind="system", hidden_tail=mx.ones((1, 4, 8), mx.bfloat16))
    b_sys_only = mgr.total_bytes()

    c_p1 = _make_dummy_cache(700)
    assert mgr.store(
        p1_ids,
        c_p1,
        kind="prompt",
        hidden_tail=mx.ones((1, 4, 8), mx.bfloat16),
        last_logits=mx.zeros((1, 1, 16), mx.float32),
    )
    # Extending p1 -> p2 replaces p1 cleanly and re-binds system without doubling global bytes
    c_p2 = _make_dummy_cache(800)
    assert mgr.store(
        p2_ids,
        c_p2,
        kind="prompt",
        hidden_tail=mx.ones((1, 4, 8), mx.bfloat16),
        last_logits=mx.zeros((1, 1, 16), mx.float32),
    )
    st = mgr.stats_dict()
    assert st["entries"] == 2  # sys + p2 (p1 superseded!)
    assert st["memory_bytes"] > b_sys_only

    # Short side-request (<512) must NOT be cached or evict sys/p2
    short_ids = list(range(10, 260))
    c_short = _make_dummy_cache(250)
    assert mgr.store(short_ids, c_short, kind="prompt") is False
    assert mgr.stats_dict()["entries"] == 2

    # Exact match hits p2 with last_logits; multimodal request hits pure-text sys prefix before 200054
    hit_exact = mgr.match(p2_ids, require_hidden=True)
    assert hit_exact is not None and len(hit_exact.token_ids) == 800 and hit_exact.last_logits is not None

    mm_prompt = sys_ids + [IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 42, 43]
    hit_mm = mgr.match(mm_prompt, require_hidden=True)
    assert hit_mm is not None and len(hit_mm.token_ids) == 600

    # Prompt containing IMAGE_TOKEN_ID is never stored
    assert mgr.store(mm_prompt, _make_dummy_cache(len(mm_prompt)), kind="prompt") is False

    # Clear removes all entries
    assert mgr.clear() == 2
    assert mgr.stats_dict()["entries"] == 0


def test_prefix_cache_synthetic_model_exact_parity() -> None:
    cfg = TextConfig(
        hidden_size=128,
        num_hidden_layers=6,
        vocab_size=256,
        unpadded_vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=16,
        rel_extent=32,
        log_scaling_n_floor=16,
        intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=3,
        loop_config=LoopConfig(core_start=1, core_end=4, num_passes=2, gate_rank=16),
    )
    mx.random.seed(0)
    with mx.stream(mx.cpu):
        model = Inkling2LoopForCausalLM(cfg, runtime=RuntimeConfig(use_fused_kernels=False, moe_top_k=2))
        model.eval()
        mx.eval(model.parameters())

        # Prefix > sliding_window_size=16 so SinkRingKVCache wraps around!
        prefix_len = 24
        full_tokens = [(i * 17 + 3) % 250 + 1 for i in range(56)]
        prefix_ids = full_tokens[:prefix_len]

        mgr = PrefixCacheManager(max_gib=0.2, min_cache_tokens=16)

        # Build cache for prefix in 2 chunks of 12 tokens
        pref_cache = model.make_cache()
        pref_cache.reserve(64)
        logits_p, caps1 = model(mx.array([prefix_ids[:12]], mx.int32), cache=pref_cache, last_only=True, capture_layer_ids=(1, 5))
        logits_p, caps2 = model(mx.array([prefix_ids[12:]], mx.int32), cache=pref_cache, last_only=True, capture_layer_ids=(1, 5))
        h_tail = mx.concatenate([mx.concatenate(caps1, axis=-1), mx.concatenate(caps2, axis=-1)], axis=1)
        mx.eval(logits_p, h_tail)
        assert mgr.store(prefix_ids, pref_cache, kind="prompt", hidden_tail=h_tail, last_logits=logits_p)

        for suffix_len in (0, 1, 5, 12, 32):
            prompt = full_tokens[: prefix_len + suffix_len]
            # 1a) Cold single-shot full prefill baseline
            cold_cache = model.make_cache()
            cold_logits, cold_caps = model(mx.array([prompt], mx.int32), cache=cold_cache, last_only=True, capture_layer_ids=(1, 5))
            cold_h = mx.concatenate(cold_caps, axis=-1)[:, -24:]
            mx.eval(cold_logits, cold_h)

            # 1b) Cold chunked baseline matching exact chunk schedule (12 + 12 + suffix)
            chunked_cache = model.make_cache()
            chunked_logits, c_caps1 = model(mx.array([prefix_ids[:12]], mx.int32), cache=chunked_cache, last_only=True, capture_layer_ids=(1, 5))
            chunked_logits, c_caps2 = model(mx.array([prefix_ids[12:]], mx.int32), cache=chunked_cache, last_only=True, capture_layer_ids=(1, 5))
            chunked_h = mx.concatenate([mx.concatenate(c_caps1, axis=-1), mx.concatenate(c_caps2, axis=-1)], axis=1)
            if suffix_len > 0:
                chunked_logits, c_caps_tail = model(
                    mx.array([prompt[prefix_len:]], mx.int32),
                    cache=chunked_cache,
                    last_only=True,
                    capture_layer_ids=(1, 5),
                )
                chunked_h = mx.concatenate([chunked_h, mx.concatenate(c_caps_tail, axis=-1)], axis=1)[:, -24:]
            mx.eval(chunked_logits, chunked_h)

            # 2) Resumed from prefix cache
            hit = mgr.match(prompt, require_hidden=True)
            assert hit is not None and len(hit.token_ids) == prefix_len
            res_cache = model.make_cache()
            rest_h, rest_logits = mgr.restore(hit, res_cache, target_len=len(prompt) + 8)
            assert rest_h is not None and rest_logits is not None
            if suffix_len == 0:
                res_logits = rest_logits
                res_h = rest_h
            else:
                res_logits, tail_caps = model(
                    mx.array([prompt[prefix_len:]], mx.int32),
                    cache=res_cache,
                    last_only=True,
                    capture_layer_ids=(1, 5),
                )
                res_h = mx.concatenate([rest_h, mx.concatenate(tail_caps, axis=-1)], axis=1)[:, -24:]
                mx.eval(res_logits, res_h)

            # Bit-exact parity against identical chunk schedule
            assert np.array_equal(
                np.asarray(chunked_logits.astype(mx.float32)),
                np.asarray(res_logits.astype(mx.float32)),
            )
            assert np.array_equal(
                np.asarray(chunked_h.astype(mx.float32)),
                np.asarray(res_h.astype(mx.float32)),
            )

            # Tight tolerance against single-shot full prefill (bf16 reduction order)
            assert np.allclose(
                np.asarray(cold_logits.astype(mx.float32)),
                np.asarray(res_logits.astype(mx.float32)),
                atol=1e-4,
            )
            assert np.allclose(
                np.asarray(cold_h.astype(mx.float32)),
                np.asarray(res_h.astype(mx.float32)),
                atol=8e-3,  # ~1 bf16 ulp near 1.0; chunking changes the reduction order
            )

            # Step 1 decode token after prefill matches bit-for-bit vs chunked and tightly vs cold!
            next_tok = mx.array([[int(mx.argmax(cold_logits[0, -1]).item())]], mx.int32)
            c_step = model(next_tok, cache=cold_cache, last_only=True)
            ch_step = model(next_tok, cache=chunked_cache, last_only=True)
            r_step = model(next_tok, cache=res_cache, last_only=True)
            mx.eval(c_step, ch_step, r_step)
            assert np.array_equal(
                np.asarray(ch_step.astype(mx.float32)),
                np.asarray(r_step.astype(mx.float32)),
            )
            assert np.allclose(
                np.asarray(c_step.astype(mx.float32)),
                np.asarray(r_step.astype(mx.float32)),
                atol=1e-4,
            )


def _run_in_new_thread(fn):
    """Run like one ThreadingHTTPServer request: a fresh thread with its own MLX streams."""
    box: dict = {}

    def _target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the test thread
            box["error"] = exc

    t = threading.Thread(target=_target)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_prefix_cache_shared_entries_usable_from_other_request_threads() -> None:
    mgr = PrefixCacheManager(max_gib=0.2, min_cache_tokens=512)
    sys_ids = list(range(1000, 1600))
    chats = [sys_ids + [base] * 100 for base in (2000, 3000)]

    def _store(ids: list[int], kind: str) -> bool:
        return mgr.store(ids, _make_dummy_cache(len(ids)), kind=kind)

    def _restore_system() -> np.ndarray:
        hit = mgr.match(sys_ids + [9] * 20)
        assert hit is not None and len(hit.token_ids) == 600
        cache = _make_dummy_cache(1)
        mgr.restore(hit, cache, target_len=640)
        kv = next(v.kv for v in cache.visits if isinstance(v.kv, SinkKVCache))
        assert kv.offset == 600
        return np.asarray(kv.keys[..., :600, :].astype(mx.float32))

    assert _run_in_new_thread(lambda: _store(sys_ids, "system"))
    for ids in chats:
        # Each chat re-binds "system" to slices of its own global KV
        assert _run_in_new_thread(lambda ids=ids: _store(ids, "prompt"))
        assert np.all(_run_in_new_thread(_restore_system) == np.float32(len(ids)))

    # Evicting the owner hands the shared KV over; it must stay readable from later requests too
    longer = chats[1] + [4000] * 100
    assert _run_in_new_thread(lambda: _store(chats[1] + [5000] * 50, "system"))
    assert _run_in_new_thread(lambda: _store(longer, "prompt"))

    def _evict_owner() -> None:
        with mgr._lock:
            owner = next(e for e in mgr._entries.values() if e.token_ids == tuple(longer))
            mgr._evict_entry_unlocked(owner.entry_id)

    _run_in_new_thread(_evict_owner)
    assert np.all(_run_in_new_thread(_restore_system) == np.float32(len(longer)))


def test_cache_clear_reports_busy_while_generating(monkeypatch) -> None:
    monkeypatch.setattr(engine_server, "CACHE_CLEAR_WAIT_S", 0.05)
    sent: list[tuple[int, dict]] = []
    handler = object.__new__(engine_server._EngineHandler)
    handler.path = "/internal/cache/clear"
    handler.state = SimpleNamespace(gpu_lock=threading.Lock(), prefix_cache=PrefixCacheManager())
    handler._send_json = lambda status, obj: sent.append((status, obj))

    with handler.state.gpu_lock:
        handler.do_POST()
    handler.do_POST()
    assert [s for s, _ in sent] == [409, 200]
    assert sent[0][1]["ok"] is False and sent[1][1] == {"ok": True, "cleared": 0}
    assert not handler.state.gpu_lock.locked()
